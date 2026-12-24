"""Offline Frozen Depth Anything V2 ViT-S Privileged Monocular Teacher for Zero-Inference-Cost Distillation."""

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
    """Loads local Depth Anything V2 ViT-S checkpoint completely offline for training-time distillation."""

    def __init__(
        self,
        ckpt_path: str | Path,
        fs_code_dir: str | Path,
        local_dinov2_repo: str | Path,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.device = device
        self.enabled = False
        self.model: Optional[nn.Module] = None

        ckpt = Path(ckpt_path)
        fs_dir = Path(fs_code_dir)
        dino_dir = Path(local_dinov2_repo)
        if not (ckpt.exists() and fs_dir.exists() and dino_dir.exists()):
            print(
                f"[Teacher] Disabled (missing local paths): ckpt={ckpt.exists()}, "
                f"fs_dir={fs_dir.exists()}, dinov2={dino_dir.exists()}"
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

        # Patch torch.hub.load temporarily to force offline local DINOv2 loading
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

            cfg = {
                "encoder": "vits",
                "features": 64,
                "out_channels": [48, 96, 192, 384],
                "use_bn": False,
                "use_clstoken": False,
                "pretrained_dino": False,
            }
            teacher = DepthAnything(cfg)
            state = torch.load(str(ckpt), map_location="cpu")
            teacher.load_state_dict(state, strict=True)
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
            self.model = teacher.to(device)
            self.enabled = True
            print(f"[Teacher] Loaded frozen Depth Anything V2 ViT-S offline from {ckpt}")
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
        # DINOv2 patch size is 14 -> resize to nearest multiple of 14 (capped around 518 on short side)
        th = max(14, int(math.ceil(h / 14.0)) * 14)
        tw = max(14, int(math.ceil(w / 14.0)) * 14)

        x = F.interpolate(left_rgb_01, size=(th, tw), mode="bilinear", align_corners=False)
        x = (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)

        use_amp = left_rgb_01.is_cuda
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            rel_depth = self.model(x)  # (B, th, tw)
        if rel_depth.dim() == 3:
            rel_depth = rel_depth.unsqueeze(1)
        rel_depth = F.interpolate(rel_depth.float(), size=(h, w), mode="bilinear", align_corners=False)
        return rel_depth.clamp(min=0.0)

    @torch.no_grad()
    def infer_rich(self, left_rgb_01: torch.Tensor) -> Optional[Dict[str, torch.Tensor]]:
        """Single-pass extraction of relative depth + multi-scale DPT (1/8, 1/16) & DINOv2 (1/32) features.

        Runs strictly on the already-loaded frozen Depth Anything V2 ViT-S (zero extra GPU parameters).
        """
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

            # Semantic DINOv2 ViT-S final-layer patch tokens: (B, 384, patch_h, patch_w)
            last_tokens = vit_feats[-1][0]
            dino_tokens = last_tokens.permute(0, 2, 1).reshape(x.shape[0], last_tokens.shape[-1], patch_h, patch_w)

            # Run DPT head once to recover both multi-scale fused features (path_2, path_3) and exact rel_depth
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
            rel_depth = F.relu(dpt.scratch.output_conv2(out))  # (B, 1, th, tw)

        h8, w8 = max(1, h // 8), max(1, w // 8)
        h16, w16 = max(1, h // 16), max(1, w // 16)
        h32, w32 = max(1, h // 32), max(1, w // 32)
        return {
            "teacher_mono_disp": F.interpolate(rel_depth.float(), size=(h, w), mode="bilinear", align_corners=False).clamp(min=0.0),
            "teacher_dpt_f8": F.interpolate(path_2.float(), size=(h8, w8), mode="bilinear", align_corners=False),
            "teacher_dpt_f16": F.interpolate(path_3.float(), size=(h16, w16), mode="bilinear", align_corners=False),
            "teacher_dino_f32": F.interpolate(dino_tokens.float(), size=(h32, w32), mode="bilinear", align_corners=False),
        }
