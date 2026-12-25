"""Stereo dataset loaders for existing 3090 datasets (Booster, KITTI15, Middlebury, ETH3D) + VKITTI2 + SceneFlow."""

from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .pfm_io import read_kitti_disp, read_pfm, read_pfm_bytes, read_rgb_uint8, vkitti2_depth_to_disp

# Held-out 8 Booster validation scenes (zero scene overlap with the 30 train scenes)
BOOSTER_VAL_SCENES = {
    "Bedroom",
    "Bottles1",
    "CoffeeMaker",
    "Fridge",
    "Moka",
    "Oven2",
    "TV",
    "Vodka",
}

# Strictly excluded validation scenes from PublicLite Middlebury-Q split (zero train-val leakage!)
MIDDLEBURY14_VAL_FORBIDDEN = {"Teddy", "Vintage"}


def get_booster_fs_cache_relpath(scene: str, left_path: Path) -> Path:
    """Deterministic cache relative path for Booster train pairs."""
    return Path("booster") / f"{scene}__{left_path.stem}.npy"


def get_public_fs_cache_relpath(subset: str, left_rel: str) -> Path:
    """Deterministic cache relative path for PublicLite train pairs."""
    slug = str(Path(left_rel).with_suffix("")).replace("\\", "__").replace("/", "__")
    return Path("public") / f"{subset}__{slug}.npy"


def get_mb14_fs_cache_relpath(scene: str, right_name: str) -> Path:
    """Deterministic cache relative path for leak-free Middlebury-2014 train pairs."""
    return Path("mb14") / f"{scene}__{Path(right_name).stem}.npy"


def prepare_booster_cache(
    booster_balanced_dir: str | Path,
    cache_dir: str | Path,
    target_w: int = 1028,
    target_h: int = 752,
    only_scenes: Optional[Sequence[str]] = None,
) -> Path:
    """Pre-downsample 12MP Booster scenes to Quarter resolution (752x1028) for fast I/O."""
    src_root = Path(booster_balanced_dir)
    dst_root = Path(cache_dir)
    dst_root.mkdir(parents=True, exist_ok=True)
    done_marker = dst_root / ("_READY_SUBSET.json" if only_scenes else "_READY_FULL.json")
    if done_marker.exists() and not only_scenes:
        return dst_root

    scenes = sorted([p for p in src_root.iterdir() if p.is_dir()])
    if only_scenes:
        allow = set(only_scenes)
        scenes = [s for s in scenes if s.name in allow]

    cached_count = 0
    for scene_dir in scenes:
        disp_path = scene_dir / "disp_00.npy"
        cam0_dir = scene_dir / "camera_00"
        cam2_dir = scene_dir / "camera_02"
        if not (disp_path.exists() and cam0_dir.exists() and cam2_dir.exists()):
            continue

        out_scene = dst_root / scene_dir.name
        out_disp = out_scene / "disp_00.npy"
        out_mask = out_scene / "mask_cat.png"
        out_cam0 = out_scene / "camera_00"
        out_cam2 = out_scene / "camera_02"
        out_cam0.mkdir(parents=True, exist_ok=True)
        out_cam2.mkdir(parents=True, exist_ok=True)

        if not out_disp.exists():
            raw_disp = np.load(disp_path).astype(np.float32)
            orig_h, orig_w = raw_disp.shape[:2]
            scale_x = float(target_w) / float(orig_w)
            disp_q = np.array(
                Image.fromarray(raw_disp, mode="F").resize((target_w, target_h), Image.Resampling.NEAREST),
                dtype=np.float32,
            ) * scale_x
            disp_q[~np.isfinite(disp_q)] = 0.0
            disp_q[disp_q < 0.0] = 0.0
            np.save(out_disp, disp_q)

        mask_src = scene_dir / "mask_cat.png"
        if mask_src.exists() and not out_mask.exists():
            with Image.open(mask_src) as m_im:
                m_q = m_im.convert("L").resize((target_w, target_h), Image.Resampling.NEAREST)
                m_q.save(out_mask)

        for im0_path in sorted(cam0_dir.glob("*.png")):
            im2_path = cam2_dir / im0_path.name
            if not im2_path.exists():
                continue
            dst0 = out_cam0 / im0_path.name
            dst2 = out_cam2 / im0_path.name
            if not dst0.exists():
                with Image.open(im0_path) as im:
                    im.convert("RGB").resize((target_w, target_h), Image.Resampling.BILINEAR).save(dst0)
            if not dst2.exists():
                with Image.open(im2_path) as im:
                    im.convert("RGB").resize((target_w, target_h), Image.Resampling.BILINEAR).save(dst2)
            cached_count += 1

    done_marker.write_text(json.dumps({"scenes": len(scenes), "pairs": cached_count}, indent=2), encoding="utf-8")
    return dst_root


class BoosterCachedDataset(Dataset):
    """Booster Quarter-res dataset with dense GT disparity, ToM material masks, and optional FS teacher cache."""

    def __init__(
        self,
        cache_dir: str | Path,
        split: str = "train",
        augmentor: Optional[Callable] = None,
        repeat: int = 1,
        fs_cache_dir: Optional[str | Path] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.augmentor = augmentor
        self.fs_cache_root = Path(fs_cache_dir) if (fs_cache_dir and split == "train") else None
        self.samples: List[Dict[str, Any]] = []

        for scene_dir in sorted(self.cache_dir.iterdir()):
            if not scene_dir.is_dir():
                continue
            is_val = scene_dir.name in BOOSTER_VAL_SCENES
            if (split == "val" and not is_val) or (split == "train" and is_val):
                continue
            disp_p = scene_dir / "disp_00.npy"
            mask_p = scene_dir / "mask_cat.png"
            cam0_dir = scene_dir / "camera_00"
            cam2_dir = scene_dir / "camera_02"
            if not (disp_p.exists() and cam0_dir.exists() and cam2_dir.exists()):
                continue
            for left_p in sorted(cam0_dir.glob("*.png")):
                right_p = cam2_dir / left_p.name
                if right_p.exists():
                    fs_p = (
                        self.fs_cache_root / get_booster_fs_cache_relpath(scene_dir.name, left_p)
                        if self.fs_cache_root is not None
                        else None
                    )
                    self.samples.append(
                        {
                            "scene": scene_dir.name,
                            "left": left_p,
                            "right": right_p,
                            "disp": disp_p,
                            "mask": mask_p if mask_p.exists() else None,
                            "fs_disp": fs_p,
                        }
                    )

        if repeat > 1 and self.samples:
            self.samples = self.samples * repeat

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]
        left_u8 = read_rgb_uint8(s["left"])
        right_u8 = read_rgb_uint8(s["right"])
        disp = np.load(s["disp"]).astype(np.float32)
        if s["mask"] is not None:
            raw_m = np.array(Image.open(s["mask"]).convert("L"), dtype=np.int64)
            # Booster categories: 0=Lambertian, 1=Specular, 2=Transparent/Highly Reflective, 3+=Mirror
            tom_mask = np.clip(raw_m, 0, 3)
        else:
            tom_mask = np.zeros(disp.shape, dtype=np.int64)

        fs_disp = None
        if s["fs_disp"] is not None and s["fs_disp"].exists():
            fs_disp = np.load(s["fs_disp"]).astype(np.float32)

        if self.augmentor is not None:
            return self.augmentor(left_u8, right_u8, disp, tom_mask, fs_teacher_disp=fs_disp)

        return {
            "left": torch.from_numpy((left_u8.astype(np.float32) / 255.0).transpose(2, 0, 1).copy()),
            "right": torch.from_numpy((right_u8.astype(np.float32) / 255.0).transpose(2, 0, 1).copy()),
            "disp_gt": torch.from_numpy(disp[None, ...].copy()),
            "tom_mask": torch.from_numpy(tom_mask[None, ...].copy()),
        }


class PublicLiteDataset(Dataset):
    """Loads existing KITTI-15, Middlebury-Q, and ETH3D pairs from data_public_lite/dataset_index.json."""

    def __init__(
        self,
        index_json: str | Path,
        subsets: Sequence[str] = ("kitti15", "middlebury_q", "eth3d"),
        split: str = "train",
        augmentor: Optional[Callable] = None,
        repeat: int = 1,
        fs_cache_dir: Optional[str | Path] = None,
    ) -> None:
        self.augmentor = augmentor
        self.fs_cache_root = Path(fs_cache_dir) if (fs_cache_dir and split == "train") else None
        with open(index_json, "r", encoding="utf-8") as f:
            meta = json.load(f)
        root = Path(meta["data_root"])
        self.samples: List[Dict[str, Any]] = []

        for name in subsets:
            entries = meta["datasets"].get(name, [])
            n = len(entries)
            if n == 0:
                continue
            val_cut = max(1, int(round(0.15 * n)))
            selected = entries[-val_cut:] if split == "val" else entries[:-val_cut]
            for e in selected:
                left_p = root / e["left"]
                right_p = root / e["right"]
                disp_rel = e.get("gt_disp_occ") or e["gt_disp"]
                disp_p = root / disp_rel
                if left_p.exists() and right_p.exists() and disp_p.exists():
                    fs_p = (
                        self.fs_cache_root / get_public_fs_cache_relpath(name, e["left"])
                        if self.fs_cache_root is not None
                        else None
                    )
                    self.samples.append(
                        {
                            "subset": name,
                            "left_rel": e["left"],
                            "left": left_p,
                            "right": right_p,
                            "disp": disp_p,
                            "is_pfm": str(disp_p).lower().endswith(".pfm"),
                            "fs_disp": fs_p,
                        }
                    )

        if repeat > 1 and self.samples:
            self.samples = self.samples * repeat

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]
        left_u8 = read_rgb_uint8(s["left"])
        right_u8 = read_rgb_uint8(s["right"])
        disp = read_pfm(s["disp"]) if s["is_pfm"] else read_kitti_disp(s["disp"])

        fs_disp = None
        if s["fs_disp"] is not None and s["fs_disp"].exists():
            fs_disp = np.load(s["fs_disp"]).astype(np.float32)

        if self.augmentor is not None:
            return self.augmentor(left_u8, right_u8, disp, None, fs_teacher_disp=fs_disp)

        return {
            "left": torch.from_numpy((left_u8.astype(np.float32) / 255.0).transpose(2, 0, 1).copy()),
            "right": torch.from_numpy((right_u8.astype(np.float32) / 255.0).transpose(2, 0, 1).copy()),
            "disp_gt": torch.from_numpy(disp[None, ...].copy()),
        }


class VKITTI2Dataset(Dataset):
    """Virtual KITTI 2.0.3 stereo loader (Camera_0 Left, Camera_1 Right, depth_cm -> disparity)."""

    def __init__(self, vkitti_root: str | Path, augmentor: Optional[Callable] = None) -> None:
        self.augmentor = augmentor
        root = Path(vkitti_root)
        self.samples: List[Tuple[Path, Path, Path]] = []

        if not root.exists():
            return

        # Support both extracted directly in root or inside vkitti_2.0.3_rgb / vkitti_2.0.3_depth subdirs
        rgb_candidates = [root / "vkitti_2.0.3_rgb", root]
        depth_candidates = [root / "vkitti_2.0.3_depth", root]
        rgb_base = next((p for p in rgb_candidates if (p / "Scene01").exists()), None)
        depth_base = next((p for p in depth_candidates if (p / "Scene01").exists()), None)
        if rgb_base is None or depth_base is None:
            return

        for scene_dir in sorted(rgb_base.glob("Scene*")):
            for cond_dir in sorted(scene_dir.iterdir()):
                cam0_dir = cond_dir / "frames" / "rgb" / "Camera_0"
                cam1_dir = cond_dir / "frames" / "rgb" / "Camera_1"
                depth0_dir = depth_base / scene_dir.name / cond_dir.name / "frames" / "depth" / "Camera_0"
                if not (cam0_dir.exists() and cam1_dir.exists() and depth0_dir.exists()):
                    continue
                for l_path in sorted(cam0_dir.glob("rgb_*.*")):
                    r_path = cam1_dir / l_path.name
                    stem_id = l_path.stem.replace("rgb_", "")
                    d_path = depth0_dir / f"depth_{stem_id}.png"
                    if r_path.exists() and d_path.exists():
                        self.samples.append((l_path, r_path, d_path))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        l_path, r_path, d_path = self.samples[idx]
        left_u8 = read_rgb_uint8(l_path)
        right_u8 = read_rgb_uint8(r_path)
        disp = vkitti2_depth_to_disp(d_path)
        if self.augmentor is not None:
            return self.augmentor(left_u8, right_u8, disp, None)
        return {
            "left": torch.from_numpy((left_u8.astype(np.float32) / 255.0).transpose(2, 0, 1).copy()),
            "right": torch.from_numpy((right_u8.astype(np.float32) / 255.0).transpose(2, 0, 1).copy()),
            "disp_gt": torch.from_numpy(disp[None, ...].copy()),
        }


class SceneFlowDataset(Dataset):
    """SceneFlow (Driving + Monkaa cleanpass + disparity .pfm) stereo dataset loader."""

    def __init__(self, sceneflow_root: str | Path, augmentor: Optional[Callable] = None) -> None:
        self.augmentor = augmentor
        root = Path(sceneflow_root)
        self.samples: List[Tuple[Path, Path, Path]] = []
        if not root.exists():
            return

        # Walk root and any child directories (handles Driving/driving, Monkaa/monkaa, FlyingThings3D)
        sub_roots = [root] + [p for p in sorted(root.iterdir()) if p.is_dir()]
        seen_left = set()
        for sub_root in sub_roots:
            disp_root = sub_root / "disparity"
            if not disp_root.exists():
                continue
            for pass_name in ("frames_finalpass", "frames_cleanpass"):
                rgb_root = sub_root / pass_name
                if not rgb_root.exists():
                    continue
                for dirpath, _dirnames, filenames in os.walk(rgb_root):
                    dp = Path(dirpath)
                    if dp.name.lower() != "left":
                        continue
                    right_dir = dp.parent / ("right" if dp.name == "left" else "Right")
                    if not right_dir.exists():
                        continue
                    rel = dp.relative_to(rgb_root)
                    disp_dir = disp_root / rel
                    if not disp_dir.exists():
                        continue
                    for fname in sorted(filenames):
                        if not fname.lower().endswith((".png", ".webp", ".jpg")):
                            continue
                        l_p = dp / fname
                        if l_p in seen_left:
                            continue
                        r_p = right_dir / fname
                        d_p = disp_dir / (Path(fname).stem + ".pfm")
                        if r_p.exists() and d_p.exists():
                            seen_left.add(l_p)
                            self.samples.append((l_p, r_p, d_p))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        l_p, r_p, d_p = self.samples[idx]
        left_u8 = read_rgb_uint8(l_p)
        right_u8 = read_rgb_uint8(r_p)
        disp = read_pfm(d_p)
        if self.augmentor is not None:
            return self.augmentor(left_u8, right_u8, disp, None)
        return {
            "left": torch.from_numpy((left_u8.astype(np.float32) / 255.0).transpose(2, 0, 1).copy()),
            "right": torch.from_numpy((right_u8.astype(np.float32) / 255.0).transpose(2, 0, 1).copy()),
            "disp_gt": torch.from_numpy(disp[None, ...].copy()),
        }


def prepare_middlebury14_train_cache(
    mb14_raw_dir: str | Path,
    cache_dir: str | Path,
    max_width: int = 960,
) -> Path:
    """Cache Middlebury-2014 full-res indoor scenes (incl. E/L lighting pairs) at fast training resolution.

    Reads cleanly from readable `*.zip` archives (or readable unzipped scene directories) while strictly
    excluding validation scenes (`Teddy`, `Vintage`) so Middlebury-Q-Val remains 100% leak-free.
    """
    src_root = Path(mb14_raw_dir)
    dst_root = Path(cache_dir)
    dst_root.mkdir(parents=True, exist_ok=True)
    ready_file = dst_root / "_READY.json"
    if ready_file.exists():
        return dst_root
    if not src_root.exists():
        return dst_root

    cached_scenes: List[str] = []
    cached_pairs = 0

    # Prefer readable *.zip archives (avoids 660 permissions on extracted directories)
    zip_files = sorted(src_root.glob("*.zip"))
    for zp in zip_files:
        scene_name = zp.stem
        base_name = scene_name.replace("-perfect", "").replace("-imperfect", "")
        if any(f.lower() in base_name.lower() for f in MIDDLEBURY14_VAL_FORBIDDEN):
            continue
        if not os.access(zp, os.R_OK):
            continue
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                names = {Path(n).name: n for n in zf.namelist() if not n.endswith("/")}
                if "im0.png" not in names or "disp0.pfm" not in names:
                    continue
                r_names = [n for n in ("im1.png", "im1E.png", "im1L.png") if n in names]
                if not r_names:
                    continue

                out_scene = dst_root / scene_name
                out_scene.mkdir(parents=True, exist_ok=True)
                raw_disp = read_pfm_bytes(zf.read(names["disp0.pfm"]), name=f"{zp.name}:disp0.pfm")
                orig_h, orig_w = raw_disp.shape[:2]
                scale = min(1.0, float(max_width) / float(orig_w))
                new_w = max(320, int(round(orig_w * scale)))
                new_h = max(240, int(round(orig_h * scale)))
                actual_sx = float(new_w) / float(orig_w)

                out_disp = out_scene / "disp0.npy"
                if not out_disp.exists():
                    disp_r = np.array(
                        Image.fromarray(raw_disp, mode="F").resize((new_w, new_h), Image.Resampling.NEAREST),
                        dtype=np.float32,
                    ) * actual_sx
                    disp_r[~np.isfinite(disp_r)] = 0.0
                    disp_r[disp_r < 0.0] = 0.0
                    np.save(out_disp, disp_r)

                out_im0 = out_scene / "im0.png"
                if not out_im0.exists():
                    with Image.open(io.BytesIO(zf.read(names["im0.png"]))) as im:
                        im.convert("RGB").resize((new_w, new_h), Image.Resampling.BILINEAR).save(out_im0)

                for rn in r_names:
                    out_r = out_scene / rn
                    if not out_r.exists():
                        with Image.open(io.BytesIO(zf.read(names[rn]))) as im:
                            im.convert("RGB").resize((new_w, new_h), Image.Resampling.BILINEAR).save(out_r)
                    cached_pairs += 1
                cached_scenes.append(scene_name)
        except Exception as exc:
            print(f"[MB14-Cache] Warning: skipping {zp.name} ({exc})", flush=True)

    if cached_pairs > 0:
        ready_file.write_text(
            json.dumps({"scenes": cached_scenes, "pairs": cached_pairs, "max_width": max_width}, indent=2),
            encoding="utf-8",
        )
        print(
            f"[MB14-Cache] Cached {cached_pairs} leak-free indoor pairs across {len(cached_scenes)} scenes at {dst_root}",
            flush=True,
        )
    return dst_root


class Middlebury2014ExtraDataset(Dataset):
    """Leak-free Middlebury-2014 indoor multi-lighting stereo dataset (strictly excludes Teddy & Vintage)."""

    def __init__(
        self,
        cache_dir: str | Path,
        augmentor: Optional[Callable] = None,
        repeat: int = 1,
        fs_cache_dir: Optional[str | Path] = None,
    ) -> None:
        self.augmentor = augmentor
        self.fs_cache_root = Path(fs_cache_dir) if fs_cache_dir else None
        self.samples: List[Dict[str, Any]] = []
        root = Path(cache_dir)
        if not root.exists():
            return

        for scene_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for forbidden in MIDDLEBURY14_VAL_FORBIDDEN:
                assert forbidden.lower() not in scene_dir.name.lower(), (
                    f"Middlebury validation leakage detected: {scene_dir.name}"
                )
            im0_p = scene_dir / "im0.png"
            disp_p = scene_dir / "disp0.npy"
            if not (im0_p.exists() and disp_p.exists()):
                continue
            for r_name in ("im1.png", "im1E.png", "im1L.png"):
                im1_p = scene_dir / r_name
                if im1_p.exists():
                    fs_p = (
                        self.fs_cache_root / get_mb14_fs_cache_relpath(scene_dir.name, r_name)
                        if self.fs_cache_root is not None
                        else None
                    )
                    self.samples.append(
                        {
                            "scene": scene_dir.name,
                            "right_name": r_name,
                            "left": im0_p,
                            "right": im1_p,
                            "disp": disp_p,
                            "fs_disp": fs_p,
                        }
                    )

        if repeat > 1 and self.samples:
            self.samples = self.samples * repeat

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.samples[idx]
        left_u8 = read_rgb_uint8(s["left"])
        right_u8 = read_rgb_uint8(s["right"])
        disp = np.load(s["disp"]).astype(np.float32)

        fs_disp = None
        if s["fs_disp"] is not None and s["fs_disp"].exists():
            fs_disp = np.load(s["fs_disp"]).astype(np.float32)

        if self.augmentor is not None:
            return self.augmentor(left_u8, right_u8, disp, None, fs_teacher_disp=fs_disp)
        return {
            "left": torch.from_numpy((left_u8.astype(np.float32) / 255.0).transpose(2, 0, 1).copy()),
            "right": torch.from_numpy((right_u8.astype(np.float32) / 255.0).transpose(2, 0, 1).copy()),
            "disp_gt": torch.from_numpy(disp[None, ...].copy()),
        }


class CREStereoDataset(Dataset):
    """Photorealistic CREStereo synthetic stereo loader (`*_left.jpg`, `*_right.jpg`, `*_left.disp.png` / 32.0)."""

    def __init__(self, crestereo_root: str | Path, augmentor: Optional[Callable] = None) -> None:
        self.augmentor = augmentor
        self.samples: List[Tuple[Path, Path, Path]] = []
        root = Path(crestereo_root)
        if not root.exists():
            return

        for dirpath, _dirnames, filenames in os.walk(root):
            dp = Path(dirpath)
            fset = set(filenames)
            for fname in sorted(filenames):
                if not fname.endswith("_left.jpg"):
                    continue
                stem = fname[: -len("_left.jpg")]
                r_name = f"{stem}_right.jpg"
                d_name = f"{stem}_left.disp.png"
                if r_name in fset and d_name in fset:
                    self.samples.append((dp / fname, dp / r_name, dp / d_name))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        l_p, r_p, d_p = self.samples[idx]
        left_u8 = read_rgb_uint8(l_p)
        right_u8 = read_rgb_uint8(r_p)
        with Image.open(d_p) as im:
            disp = np.array(im, dtype=np.float32) / 32.0
        disp[~np.isfinite(disp)] = 0.0
        disp[disp < 0.0] = 0.0
        if self.augmentor is not None:
            return self.augmentor(left_u8, right_u8, disp, None)
        return {
            "left": torch.from_numpy((left_u8.astype(np.float32) / 255.0).transpose(2, 0, 1).copy()),
            "right": torch.from_numpy((right_u8.astype(np.float32) / 255.0).transpose(2, 0, 1).copy()),
            "disp_gt": torch.from_numpy(disp[None, ...].copy()),
        }
