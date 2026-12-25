"""Offline Frozen Depth Anything V2 (ViT-L or ViT-S) Privileged Monocular Teacher for Zero-Inference-Cost Distillation."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrivilegedMonoTeacher(nn.Module):
    """Loads local Depth Anything V2 (ViT-L or ViT-S) completely offline for training-time distillation.

    Supports extracting DepthAnything-ViT-L (335M, 1024-dim DINOv2-L + 256-dim DPT-L) directly from
    the local FoundationStereo checkpoint (`feature.dino.depth_anything.*`) and caching it in BF16/FP16
    for instant startup and tiny (~0.67 GB) GPU VRAM footprint.
    """

    def __init__(
        self,
        ckpt_path: str | Path,
        fs_code_dir: str | Path,
        local_dinov2_repo: str | Path,
        device: torch.device,
        encoder: str = "vits",
        fs_ckpt_path: Optional[str | Path] = None,
        vitl_cache_path: Optional[str | Path] = None,
    ) -> None:
        super().__init__()
        self.device = device
        self.enabled = False
        self.encoder = encoder.lower()
        self.dpt_dim = 256 if self.encoder == "vitl" else 64
        self.dino_dim = 1024 if self.encoder == "vitl" else 384
        self.model: Optional[nn.Module] = None

        fs_dir = Path(fs_code_dir)
        dino_dir = Path(local_dinov2_repo)
        if not (fs_dir.exists() and dino_dir.exists()):
            print(
                f"[Teacher] Disabled (missing local dirs): fs_dir={fs_dir.exists()}, dinov2={dino_dir.exists()}"
            )
            return

        if str(fs_dir) not in sys.path:
            sys.path.insert(0, str(fs_dir))

        # Patch Python 3.10+ union type annotations inside writable local dinov2 cache for Python 3.9
        if sys.version_info < (3, 10) and (dino_dir / "dinov2").exists():
            for py_file in (dino_dir / "dinov2").rglob("*.py"):
                try:
                    if not os.access(py_file, os.W_OK):
                        continue
                    txt = py_file.read_text(encoding="utf-8")
                    if " | " in txt and "from __future__ import annotations" not in txt:
                        py_file.write_text("from __future__ import annotations\n" + txt, encoding="utf-8")
                except Exception:
                    pass

        orig_hub_load = torch.hub.load

        def _local_hub_load(repo_or_dir, model_name, *args, **kwargs):
            if "dinov2" in str(repo_or_dir):
                kwargs["source"] = "local"
                kwargs["pretrained"] = False
                return orig_hub_load(str(dino_dir), model_name, *args, **kwargs)
            return orig_hub_load(repo_or_dir, model_name, *args, **kwargs)

        try:
            torch.hub.load = _local_hub_load
            from depth_anything.dpt import DepthAnything

            state = None
            loaded_src = ""
            if self.encoder == "vitl":
                cache_p = Path(vitl_cache_path) if vitl_cache_path else None
                if cache_p is not None and cache_p.exists():
                    state = torch.load(str(cache_p), map_location="cpu", weights_only=False)
                    loaded_src = str(cache_p)
                elif fs_ckpt_path is not None and Path(fs_ckpt_path).exists():
                    raw_fs = torch.load(str(fs_ckpt_path), map_location="cpu", weights_only=False)
                    sd_fs = raw_fs.get("model", raw_fs)
                    prefix = "feature.dino.depth_anything."
                    extracted = {k[len(prefix) :]: v for k, v in sd_fs.items() if k.startswith(prefix)}
                    if extracted:
                        state = extracted
                        loaded_src = f"{fs_ckpt_path} (extracted DepthAnything-ViT-L)"
                        if cache_p is not None:
                            cache_p.parent.mkdir(parents=True, exist_ok=True)
                            fp16_sd = {k: (v.half() if v.is_floating_point() else v) for k, v in extracted.items()}
                            torch.save(fp16_sd, str(cache_p))
                            print(f"[Teacher] Cached standalone DepthAnything-ViT-L weights at {cache_p}", flush=True)
                if state is None:
                    print("[Teacher] ViT-L checkpoint not found; falling back to ViT-S.", flush=True)
                    self.encoder = "vits"
                    self.dpt_dim = 64
                    self.dino_dim = 384

            if self.encoder == "vitl":
                cfg = {
                    "encoder": "vitl",
                    "features": 256,
                    "out_channels": [256, 512, 1024, 1024],
                    "use_bn": False,
                    "use_clstoken": False,
                    "pretrained_dino": False,
                }
            else:
                ckpt = Path(ckpt_path)
                if not ckpt.exists():
                    print(f"[Teacher] Disabled (missing ckpt): {ckpt}")
                    return
                state = torch.load(str(ckpt), map_location="cpu", weights_only=False)
                loaded_src = str(ckpt)
                cfg = {
                    "encoder": "vits",
                    "features": 64,
                    "out_channels": [48, 96, 192, 384],
                    "use_bn": False,
                    "use_clstoken": False,
                    "pretrained_dino": False,
                }

            teacher = DepthAnything(cfg)
            teacher.load_state_dict(state, strict=True)
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
            # Store large ViT-L weights in BF16 on CUDA (~0.67 GB VRAM instead of 1.34 GB)
            if device.type == "cuda" and self.encoder == "vitl" and torch.cuda.is_bf16_supported():
                teacher = teacher.to(device=device, dtype=torch.bfloat16)
            else:
                teacher = teacher.to(device)
            self.model = teacher
            self.enabled = True
            print(
                f"[Teacher] Loaded frozen Depth Anything V2 ({self.encoder.upper()}, "
                f"dpt_dim={self.dpt_dim}, dino_dim={self.dino_dim}) offline from {loaded_src}",
                flush=True,
            )
        except Exception as exc:
            print(f"[Teacher] Warning: failed to initialize Depth Anything V2 teacher ({exc}); continuing without it.")
            self.model = None
            self.enabled = False
        finally:
            torch.hub.load = orig_hub_load

        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1), persistent=False
        )

    @torch.no_grad()
    def infer(self, left_rgb_01: torch.Tensor) -> Optional[torch.Tensor]:
        """Return relative inverse-depth prior (B, 1, H, W) for a batch of [0, 1] left images."""
        if not self.enabled or self.model is None:
            return None

        _, _, h, w = left_rgb_01.shape
        th = max(14, int(math.ceil(h / 14.0)) * 14)
        tw = max(14, int(math.ceil(w / 14.0)) * 14)

        x = F.interpolate(left_rgb_01, size=(th, tw), mode="bilinear", align_corners=False)
        x = (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)

        use_amp = left_rgb_01.is_cuda
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            rel_depth = self.model(x)
        if rel_depth.dim() == 3:
            rel_depth = rel_depth.unsqueeze(1)
        rel_depth = F.interpolate(rel_depth.float(), size=(h, w), mode="bilinear", align_corners=False)
        return rel_depth.clamp(min=0.0)

    @torch.no_grad()
    def infer_rich(self, left_rgb_01: torch.Tensor) -> Optional[Dict[str, torch.Tensor]]:
        """Single-pass extraction of relative depth + multi-scale DPT (1/8, 1/16) & DINOv2 (1/32) features."""
        if not self.enabled or self.model is None:
            return None

        _, _, h, w = left_rgb_01.shape
        th = max(14, int(math.ceil(h / 14.0)) * 14)
        tw = max(14, int(math.ceil(w / 14.0)) * 14)

        x = F.interpolate(left_rgb_01, size=(th, tw), mode="bilinear", align_corners=False)
        x = (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)

        use_amp = left_rgb_01.is_cuda
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            vit_feats = self.model.pretrained.get_intermediate_layers(x, 4, return_class_token=True)
            patch_size = self.model.pretrained.patch_size
            patch_h, patch_w = th // patch_size, tw // patch_size

            last_tokens = vit_feats[-1][0]
            dino_tokens = last_tokens.permute(0, 2, 1).reshape(x.shape[0], last_tokens.shape[-1], patch_h, patch_w)

            dpt = self.model.depth_head
            proj_layers = []
            for i, feat in enumerate(vit_feats):
                if dpt.use_clstoken:
                    tok, cls_tok = feat[0], feat[1]
                    tok = dpt.readout_projects[i](torch.cat((tok, cls_tok.unsqueeze(1).expand_as(tok)), -1))
                else:
                    tok = feat[0]
                tok_2d = tok.permute(0, 2, 1).reshape(tok.shape[0], tok.shape[-1], patch_h, patch_w)
                proj_layers.append(dpt.resize_layers[i](dpt.projects[i](tok_2d)))

            l1, l2, l3, l4 = proj_layers
            l1_rn = dpt.scratch.layer1_rn(l1)
            l2_rn = dpt.scratch.layer2_rn(l2)
            l3_rn = dpt.scratch.layer3_rn(l3)
            l4_rn = dpt.scratch.layer4_rn(l4)

            path_4 = dpt.scratch.refinenet4(l4_rn, size=l3_rn.shape[2:])
            path_3 = dpt.scratch.refinenet3(path_4, l3_rn, size=l2_rn.shape[2:])
            path_2 = dpt.scratch.refinenet2(path_3, l2_rn, size=l1_rn.shape[2:])
            path_1 = dpt.scratch.refinenet1(path_2, l1_rn)

            out = dpt.scratch.output_conv1(path_1)
            out = F.interpolate(out, (int(patch_h * patch_size), int(patch_w * patch_size)), mode="bilinear", align_corners=True)
            rel_depth = F.relu(dpt.scratch.output_conv2(out))

        h8, w8 = max(1, h // 8), max(1, w // 8)
        h16, w16 = max(1, h // 16), max(1, w // 16)
        h32, w32 = max(1, h // 32), max(1, w // 32)
        return {
            "teacher_mono_disp": F.interpolate(rel_depth.float(), size=(h, w), mode="bilinear", align_corners=False).clamp(min=0.0),
            "teacher_dpt_f8": F.interpolate(path_2.float(), size=(h8, w8), mode="bilinear", align_corners=False),
            "teacher_dpt_f16": F.interpolate(path_3.float(), size=(h16, w16), mode="bilinear", align_corners=False),
            "teacher_dino_f32": F.interpolate(dino_tokens.float(), size=(h32, w32), mode="bilinear", align_corners=False),
        }
