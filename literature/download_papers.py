#!/usr/bin/env python3
"""Download open-access arXiv PDFs and metadata for the PrismaStereo literature corpus."""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

PAPERS: List[Dict[str, str]] = [
    # Group A: Lightweight & Real-Time Edge Stereo
    {"code": "A01", "group": "A_Lightweight_Edge_Stereo", "short": "LightStereo", "arxiv_id": "2406.19833", "venue": "ICRA 2025 / arXiv 2024"},
    {"code": "A02", "group": "A_Lightweight_Edge_Stereo", "short": "FastFoundationStereo", "arxiv_id": "2512.11130", "venue": "arXiv Dec 2025"},
    {"code": "A03", "group": "A_Lightweight_Edge_Stereo", "short": "LiteAnyStereo", "arxiv_id": "2511.16555", "venue": "CVPR 2026 / arXiv Nov 2025"},
    {"code": "A04", "group": "A_Lightweight_Edge_Stereo", "short": "LiteMatch", "arxiv_id": "2606.31636", "venue": "arXiv Jun 2026"},
    {"code": "A05", "group": "A_Lightweight_Edge_Stereo", "short": "CGIStereo", "arxiv_id": "2301.02789", "venue": "BMVC 2023"},
    {"code": "A06", "group": "A_Lightweight_Edge_Stereo", "short": "MobileStereoNet", "arxiv_id": "2108.09770", "venue": "WACV 2022"},
    {"code": "A07", "group": "A_Lightweight_Edge_Stereo", "short": "HITNet", "arxiv_id": "2007.12140", "venue": "CVPR 2021"},
    {"code": "A08", "group": "A_Lightweight_Edge_Stereo", "short": "LightEndoStereo", "arxiv_id": "2503.00731", "venue": "arXiv Mar 2025"},
    # Group B: Non-Lambertian Stereo (Mirrors, Transparent, Specular / ToM)
    {"code": "B01", "group": "B_NonLambertian_ToM_Stereo", "short": "Booster", "arxiv_id": "2301.08245", "venue": "TPAMI 2024 / CVPR 2022"},
    {"code": "B02", "group": "B_NonLambertian_ToM_Stereo", "short": "SMDNets", "arxiv_id": "2104.03866", "venue": "CVPR 2021"},
    {"code": "B03", "group": "B_NonLambertian_ToM_Stereo", "short": "TranScene", "arxiv_id": "2505.14008", "venue": "arXiv May 2025"},
    {"code": "B04", "group": "B_NonLambertian_ToM_Stereo", "short": "ARStereo", "arxiv_id": "2612.21621", "venue": "AAAI / arXiv Dec 2026"},
    {"code": "B05", "group": "B_NonLambertian_ToM_Stereo", "short": "GREATEN", "arxiv_id": "2604.09142", "venue": "arXiv Apr 2026"},
    # Group C: Stereo Foundation Models & Monocular Priors
    {"code": "C01", "group": "C_Foundation_Monocular_Priors", "short": "FoundationStereo", "arxiv_id": "2501.09898", "venue": "CVPR 2025"},
    {"code": "C02", "group": "C_Foundation_Monocular_Priors", "short": "MonSterPP", "arxiv_id": "2501.08643", "venue": "CVPR 2025 / TPAMI"},
    {"code": "C03", "group": "C_Foundation_Monocular_Priors", "short": "DEFOMStereo", "arxiv_id": "2501.09466", "venue": "CVPR 2025"},
    {"code": "C04", "group": "C_Foundation_Monocular_Priors", "short": "DepthAnythingV2", "arxiv_id": "2406.09414", "venue": "NeurIPS 2024"},
    # Group D: Cross-Domain Enablers
    {"code": "D01", "group": "D_CrossDomain_Enablers", "short": "MobileOne", "arxiv_id": "2206.04040", "venue": "CVPR 2023"},
    {"code": "D02", "group": "D_CrossDomain_Enablers", "short": "Mamba", "arxiv_id": "2312.00752", "venue": "COLM 2024 / arXiv 2023"},
    {"code": "D03", "group": "D_CrossDomain_Enablers", "short": "DeepEvidentialRegression", "arxiv_id": "1910.02600", "venue": "NeurIPS 2020"},
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AcademicLiteratureManager/1.0"
}


def fetch_arxiv_metadata(arxiv_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    url = f"http://export.arxiv.org/api/query?id_list={','.join(arxiv_ids)}&max_results={len(arxiv_ids) + 5}"
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        xml_data = resp.read()
    root = ET.fromstring(xml_data)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    meta: Dict[str, Dict[str, Any]] = {}
    for entry in root.findall("a:entry", ns):
        full_id = entry.find("a:id", ns).text.split("/abs/")[-1]
        base_id = full_id.split("v")[0]
        title = " ".join(entry.find("a:title", ns).text.split())
        summary = " ".join(entry.find("a:summary", ns).text.split())
        published = entry.find("a:published", ns).text[:10]
        updated = entry.find("a:updated", ns).text[:10]
        authors = [a.find("a:name", ns).text for a in entry.findall("a:author", ns)]
        meta[base_id] = {
            "versioned_id": full_id,
            "title": title,
            "authors": authors,
            "published": published,
            "updated": updated,
            "abstract": summary,
            "abs_url": f"https://arxiv.org/abs/{base_id}",
            "pdf_url": f"https://arxiv.org/pdf/{base_id}.pdf",
        }
    return meta


def download_single_pdf(item: Dict[str, str], papers_dir: Path) -> Dict[str, Any]:
    arxiv_id = item["arxiv_id"]
    filename = f"{item['code']}_{item['short']}_{arxiv_id}.pdf"
    dest = papers_dir / filename

    if dest.exists() and dest.stat().st_size > 10_000:
        with open(dest, "rb") as f:
            if f.read(4) == b"%PDF":
                return {
                    "code": item["code"],
                    "filename": filename,
                    "status": "cached",
                    "size_bytes": dest.stat().st_size,
                    "error": None,
                }

    urls = [
        f"https://arxiv.org/pdf/{arxiv_id}.pdf",
        f"https://export.arxiv.org/pdf/{arxiv_id}.pdf",
    ]
    last_err = None
    for attempt in range(2):
        for url in urls:
            try:
                req = urllib.request.Request(url, headers=HEADERS)
                with urllib.request.urlopen(req, timeout=45) as resp:
                    data = resp.read()
                if len(data) > 10_000 and data[:4] == b"%PDF":
                    tmp = dest.with_suffix(".pdf.tmp")
                    tmp.write_bytes(data)
                    os.replace(tmp, dest)
                    return {
                        "code": item["code"],
                        "filename": filename,
                        "status": "downloaded",
                        "size_bytes": len(data),
                        "error": None,
                    }
                last_err = f"Invalid PDF header from {url} (len={len(data)})"
            except Exception as exc:
                last_err = f"{url}: {exc}"
        time.sleep(1.5)

    return {
        "code": item["code"],
        "filename": filename,
        "status": "failed",
        "size_bytes": 0,
        "error": last_err,
    }


def main() -> int:
    lit_dir = Path(__file__).resolve().parent
    papers_dir = lit_dir / "papers"
    papers_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/2] Fetching arXiv metadata for {len(PAPERS)} papers...")
    meta_map = fetch_arxiv_metadata([p["arxiv_id"] for p in PAPERS])
    print(f"      Retrieved metadata for {len(meta_map)}/{len(PAPERS)} papers.")

    print(f"[2/2] Downloading open-access PDFs into {papers_dir} (max_workers=3)...")
    dl_results: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(download_single_pdf, item, papers_dir): item for item in PAPERS}
        for fut in as_completed(futures):
            res = fut.result()
            dl_results[res["code"]] = res
            size_mb = res["size_bytes"] / (1024 * 1024)
            print(f"  [{res['status']:10s}] {res['filename']} ({size_mb:.2f} MB)" + (f" ERR={res['error']}" if res["error"] else ""))

    manifest_entries: List[Dict[str, Any]] = []
    ok_count = 0
    for item in PAPERS:
        m = meta_map.get(item["arxiv_id"], {})
        d = dl_results[item["code"]]
        if d["status"] in ("downloaded", "cached"):
            ok_count += 1
        manifest_entries.append({
            **item,
            **m,
            "local_pdf": f"papers/{d['filename']}",
            "download_status": d["status"],
            "size_bytes": d["size_bytes"],
            "download_error": d["error"],
        })

    manifest_path = lit_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"total": len(PAPERS), "downloaded_ok": ok_count, "papers": manifest_entries}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone: {ok_count}/{len(PAPERS)} PDFs available. Manifest written to {manifest_path}")
    return 0 if ok_count == len(PAPERS) else 1


if __name__ == "__main__":
    sys.exit(main())
