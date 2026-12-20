#!/usr/bin/env python3
"""Multi-connection HTTP Range parallel downloader for high-speed hf-mirror.com transfers.

Pure Python stdlib (zero third-party dependencies). Probes Content-Length & HTTP 206 Range
support, pre-allocates target file, downloads disjoint byte ranges across 16 concurrent
worker threads using os.pwrite, and atomically renames upon exact byte-size verification.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, Tuple

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) HFMirrorFastDownloader/1.0",
}


def probe_remote(url: str, timeout: int = 20) -> Tuple[str, Optional[int], bool]:
    """Follow redirects and probe exact total size + HTTP 206 Partial Content support."""
    req = urllib.request.Request(url, headers={**HEADERS, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        final_url = resp.geturl()
        status = getattr(resp, "status", resp.getcode())
        content_range = resp.headers.get("Content-Range", "")
        content_len = resp.headers.get("Content-Length")
        if status == 206 and "/" in content_range:
            total = int(content_range.split("/")[-1].strip())
            return final_url, total, True
        if content_len is not None and status == 200:
            return final_url, int(content_len), False
        return final_url, None, False


def stream_single_connection(url: str, out_path: Path, expected_size: Optional[int]) -> None:
    tmp_path = out_path.with_name(out_path.name + ".part")
    start_byte = tmp_path.stat().st_size if tmp_path.exists() else 0
    hdrs = dict(HEADERS)
    mode = "wb"
    if start_byte > 0:
        hdrs["Range"] = f"bytes={start_byte}-"
        mode = "ab"

    req = urllib.request.Request(url, headers=hdrs)
    t0 = time.perf_counter()
    downloaded = start_byte
    last_log = t0
    with urllib.request.urlopen(req, timeout=45) as resp:
        if getattr(resp, "status", 200) == 200 and start_byte > 0:
            mode = "wb"
            downloaded = 0
        with open(tmp_path, mode) as f:
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                f.write(buf)
                downloaded += len(buf)
                now = time.perf_counter()
                if now - last_log >= 5.0:
                    mb_s = (downloaded - start_byte) / max(now - t0, 1e-3) / (1024 * 1024)
                    total_gb = (expected_size or 0) / (1024**3)
                    print(
                        f"  [HF-Stream] {out_path.name}: {downloaded / (1024**3):.2f} / {total_gb:.2f} GB @ {mb_s:.2f} MB/s",
                        flush=True,
                    )
                    last_log = now

    if expected_size is not None and tmp_path.stat().st_size != expected_size:
        raise RuntimeError(f"Size mismatch for {out_path.name}: got {tmp_path.stat().st_size}, expected {expected_size}")
    os.replace(tmp_path, out_path)


def parallel_range_download(
    url: str,
    final_url: str,
    out_path: Path,
    total_size: int,
    workers: int = 16,
    chunk_mb: int = 16,
) -> None:
    tmp_path = out_path.with_name(out_path.name + ".part")
    state_path = out_path.with_name(out_path.name + ".done_chunks")

    chunk_size = chunk_mb * 1024 * 1024
    num_chunks = (total_size + chunk_size - 1) // chunk_size

    done_chunks = set()
    if tmp_path.exists() and tmp_path.stat().st_size == total_size and state_path.exists():
        for line in state_path.read_text(encoding="utf-8").splitlines():
            if line.strip().isdigit():
                done_chunks.add(int(line.strip()))
    else:
        with open(tmp_path, "wb") as f:
            f.truncate(total_size)
        if state_path.exists():
            state_path.unlink()

    fd = os.open(str(tmp_path), os.O_RDWR)
    state_lock = threading.Lock()
    bytes_done = sum(
        min(chunk_size, total_size - idx * chunk_size) for idx in done_chunks if idx < num_chunks
    )
    session_bytes = [0]
    t0 = time.perf_counter()
    last_log = [t0]

    def fetch_chunk(idx: int) -> int:
        start = idx * chunk_size
        end = min(total_size - 1, start + chunk_size - 1)
        expected_len = end - start + 1

        for attempt in range(1, 10):
            target_u = final_url if attempt % 2 == 1 else url
            try:
                req = urllib.request.Request(target_u, headers={**HEADERS, "Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=45) as resp:
                    status = getattr(resp, "status", resp.getcode())
                    if status != 206:
                        raise RuntimeError(f"Expected HTTP 206, got {status}")
                    buf = bytearray()
                    while True:
                        block = resp.read(256 * 1024)
                        if not block:
                            break
                        buf.extend(block)
                    if len(buf) != expected_len:
                        raise RuntimeError(f"Short read on chunk {idx}: {len(buf)} != {expected_len}")
                    os.pwrite(fd, bytes(buf), start)
                return expected_len
            except Exception as exc:
                if attempt == 9:
                    raise RuntimeError(f"Chunk {idx} ({start}-{end}) failed after 9 tries: {exc}") from exc
                time.sleep(min(15.0, 0.8 * (1.6 ** attempt)))
        return 0

    try:
        pending = [i for i in range(num_chunks) if i not in done_chunks]
        print(
            f"[HF-Mirror {workers}T] {out_path.name}: total={total_size / (1024**3):.3f} GB | "
            f"chunks={len(pending)}/{num_chunks} remaining ({chunk_mb} MB each)",
            flush=True,
        )
        with open(state_path, "a", encoding="utf-8") as state_f:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fut_map = {pool.submit(fetch_chunk, i): i for i in pending}
                for fut in as_completed(fut_map):
                    c_idx = fut_map[fut]
                    got = fut.result()
                    with state_lock:
                        bytes_done += got
                        session_bytes[0] += got
                        state_f.write(f"{c_idx}\n")
                        state_f.flush()
                        now = time.perf_counter()
                        if now - last_log[0] >= 5.0 or bytes_done == total_size:
                            elapsed = max(now - t0, 1e-3)
                            speed_mbs = session_bytes[0] / elapsed / (1024 * 1024)
                            pct = 100.0 * bytes_done / max(total_size, 1)
                            print(
                                f"  [HF-Mirror {workers}T] {out_path.name}: "
                                f"{bytes_done / (1024**3):.2f} / {total_size / (1024**3):.2f} GB "
                                f"({pct:5.1f}%) @ {speed_mbs:.2f} MB/s",
                                flush=True,
                            )
                            last_log[0] = now
    finally:
        os.close(fd)

    actual_size = tmp_path.stat().st_size
    if actual_size != total_size:
        raise RuntimeError(f"Final file size mismatch: {actual_size} != {total_size}")
    os.replace(tmp_path, out_path)
    if state_path.exists():
        state_path.unlink()
    dt = max(time.perf_counter() - t0, 1e-3)
    print(
        f"[OK] Completed {out_path.name} ({total_size / (1024**3):.3f} GB in {dt:.1f}s, "
        f"avg {session_bytes[0] / dt / (1024 * 1024):.2f} MB/s)",
        flush=True,
    )


def main() -> int:
    p = argparse.ArgumentParser(description="High-speed parallel HTTP Range downloader for hf-mirror.com")
    p.add_argument("--url", required=True, type=str)
    p.add_argument("--fallback_url", default="", type=str)
    p.add_argument("--out", required=True, type=str)
    p.add_argument("--workers", default=16, type=int)
    p.add_argument("--chunk_mb", default=16, type=int)
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    urls = [args.url] + ([args.fallback_url] if args.fallback_url else [])
    last_err = None
    for u in urls:
        try:
            final_url, total_size, supports_range = probe_remote(u)
            if out_path.exists() and total_size is not None and out_path.stat().st_size == total_size:
                print(f"[SKIP] {out_path.name} already exists with exact size ({total_size} bytes)", flush=True)
                return 0

            if supports_range and total_size is not None and total_size > 4 * 1024 * 1024:
                parallel_range_download(
                    url=u,
                    final_url=final_url,
                    out_path=out_path,
                    total_size=total_size,
                    workers=args.workers,
                    chunk_mb=args.chunk_mb,
                )
            else:
                stream_single_connection(u, out_path, total_size)
            return 0
        except Exception as exc:
            last_err = exc
            print(f"[WARN] Download attempt from {u} failed: {exc}", flush=True)

    print(f"[ERROR] All download endpoints failed for {out_path.name}: {last_err}", file=sys.stderr, flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
