"""Pure-NumPy/PIL stereo augmentations with dichromatic specular injection & transparent compositing."""

from __future__ import annotations

import random
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image


def _resize_rgb(arr: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    im = Image.fromarray(arr, mode="RGB").resize((new_w, new_h), Image.Resampling.BILINEAR)
    return np.array(im, dtype=np.uint8)


def _resize_float_nearest(arr: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    im = Image.fromarray(arr, mode="F").resize((new_w, new_h), Image.Resampling.NEAREST)
    return np.array(im, dtype=np.float32)


def _resize_mask_nearest(arr: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    im = Image.fromarray(arr.astype(np.uint8), mode="L").resize((new_w, new_h), Image.Resampling.NEAREST)
    return np.array(im, dtype=np.int64)


def compute_analytical_normals(disp: np.ndarray) -> np.ndarray:
    """Estimate smooth unit surface normals (-dx, -dy, 1) from dense disparity map (H, W)."""
    h, w = disp.shape
    dx = np.zeros_like(disp, dtype=np.float32)
    dy = np.zeros_like(disp, dtype=np.float32)
    valid = disp > 0.0

    # Central finite differences where neighbors are valid
    valid_x = valid[:, 2:] & valid[:, :-2]
    dx[:, 1:-1] = np.where(valid_x, 0.5 * (disp[:, 2:] - disp[:, :-2]), 0.0)
    valid_y = valid[2:, :] & valid[:-2, :]
    dy[1:-1, :] = np.where(valid_y, 0.5 * (disp[2:, :] - disp[:-2, :]), 0.0)

    dx = np.clip(dx, -6.0, 6.0)
    dy = np.clip(dy, -6.0, 6.0)
    nz = np.ones((h, w), dtype=np.float32)
    norm = np.sqrt(dx * dx + dy * dy + nz * nz) + 1e-6
    return np.stack([-dx / norm, -dy / norm, nz / norm], axis=0).astype(np.float32)


class StereoAugmentor:
    """Standard-resolution stereo augmentation with physical non-Lambertian synthesis."""

    def __init__(
        self,
        crop_h: int = 320,
        crop_w: int = 736,
        max_disp: float = 192.0,
        enable_specular_synth: bool = True,
        enable_transparent_compositing: bool = False,
        p_specular: float = 0.40,
        p_transparent: float = 0.30,
    ) -> None:
        self.crop_h = crop_h
        self.crop_w = crop_w
        self.max_disp = max_disp
        self.enable_specular_synth = enable_specular_synth
        self.enable_transparent_compositing = enable_transparent_compositing
        self.p_specular = p_specular
        self.p_transparent = p_transparent

    @staticmethod
    def _photometric_jitter(img_f: np.ndarray) -> np.ndarray:
        """Mild brightness, contrast, gamma, and channel gain perturbation on [0, 1] float32 RGB."""
        gamma = random.uniform(0.85, 1.18)
        bright = random.uniform(0.85, 1.15)
        contrast = random.uniform(0.85, 1.15)
        ch_gain = np.array(
            [random.uniform(0.92, 1.08), random.uniform(0.92, 1.08), random.uniform(0.92, 1.08)],
            dtype=np.float32,
        ).reshape(1, 1, 3)

        out = np.power(np.clip(img_f, 1e-5, 1.0), gamma)
        mean = out.mean(axis=(0, 1), keepdims=True)
        out = (out - mean) * contrast + mean
        out = out * bright * ch_gain
        return np.clip(out, 0.0, 1.0)

    def _inject_dichromatic_specular(
        self,
        left_f: np.ndarray,
        right_f: np.ndarray,
        disp: np.ndarray,
        tom_mask: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Inject view-dependent shifted specular highlight blobs obeying Shafer's DRM."""
        h, w = disp.shape
        spec_mask = np.zeros((h, w), dtype=np.float32)
        if not self.enable_specular_synth or random.random() > self.p_specular:
            return left_f, right_f, spec_mask, tom_mask

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        num_blobs = random.randint(1, 3)
        # Shared scene illuminant tint (mostly warm/cool white)
        tint = np.array(
            [random.uniform(0.92, 1.0), random.uniform(0.92, 1.0), random.uniform(0.90, 1.0)],
            dtype=np.float32,
        ).reshape(1, 1, 3)

        for _ in range(num_blobs):
            cx = random.uniform(0.12 * w, 0.88 * w)
            cy = random.uniform(0.12 * h, 0.88 * h)
            rx = random.uniform(14.0, 56.0)
            ry = random.uniform(14.0, 56.0)
            amp = random.uniform(0.35, 0.85)

            local_d = float(disp[int(cy), int(cx)])
            # Virtual specular disparity shifts relative to true surface disparity
            delta_d = random.uniform(-12.0, 12.0)
            cx_r = cx - (local_d + delta_d)

            blob_l = np.exp(-0.5 * (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
            blob_r = np.exp(-0.5 * (((xx - cx_r) / rx) ** 2 + ((yy - cy) / ry) ** 2))

            left_f = np.clip(left_f + amp * blob_l[..., None] * tint, 0.0, 1.0)
            right_f = np.clip(right_f + amp * blob_r[..., None] * tint, 0.0, 1.0)
            spec_mask = np.maximum(spec_mask, (blob_l > 0.35).astype(np.float32))

        if tom_mask is not None:
            tom_mask = np.where((spec_mask > 0.5) & (tom_mask == 0), 1, tom_mask)
        return left_f, right_f, spec_mask, tom_mask

    def _inject_transparent_pane(
        self,
        left_f: np.ndarray,
        right_f: np.ndarray,
        disp_fg: np.ndarray,
        disp_bg: np.ndarray,
        tom_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Online physical transparent dual-layer compositing: I = alpha*I_glass + (1-alpha)*I_bg."""
        if not self.enable_transparent_compositing or random.random() > self.p_transparent:
            return left_f, right_f, disp_fg, disp_bg, tom_mask

        h, w = disp_fg.shape
        pw = random.randint(int(0.18 * w), int(0.45 * w))
        ph = random.randint(int(0.22 * h), int(0.55 * h))
        x0 = random.randint(int(0.15 * w), max(int(0.15 * w), w - pw - 8))
        y0 = random.randint(8, max(8, h - ph - 8))
        x1, y1 = x0 + pw, y0 + ph

        roi_bg = disp_fg[y0:y1, x0:x1]
        valid_roi = roi_bg[roi_bg > 0.0]
        if valid_roi.size < 64:
            return left_f, right_f, disp_fg, disp_bg, tom_mask

        bg_p85 = float(np.percentile(valid_roi, 85))
        # Ensure foreground glass plane is physically closer (larger disparity) than background
        d_center = min(self.max_disp - 12.0, bg_p85 + random.uniform(12.0, 38.0))
        if d_center <= bg_p85 + 6.0 or d_center >= self.max_disp - 4.0:
            return left_f, right_f, disp_fg, disp_bg, tom_mask

        sx = random.uniform(-0.08, 0.08)
        sy = random.uniform(-0.06, 0.06)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d_plane = np.clip(
            d_center + sx * (xx - 0.5 * (x0 + x1)) + sy * (yy - 0.5 * (y0 + y1)),
            bg_p85 + 4.0,
            self.max_disp - 2.0,
        )

        # Subtle glass reflection sheen + border frame reflection
        alpha = random.uniform(0.20, 0.48)
        glass_tint = np.array(
            [random.uniform(0.75, 0.95), random.uniform(0.82, 0.98), random.uniform(0.85, 1.0)],
            dtype=np.float32,
        ).reshape(1, 1, 3)
        grad_sheen = 0.65 + 0.35 * np.sin((xx - x0) * 0.04 + (yy - y0) * 0.03)
        glass_rgb = np.clip(glass_tint * grad_sheen[..., None], 0.0, 1.0)

        # Subtle bright frame border (4px) around glass pane
        border = np.zeros((ph, pw), dtype=np.float32)
        border[:4, :] = 1.0
        border[-4:, :] = 1.0
        border[:, :4] = 1.0
        border[:, -4:] = 1.0
        alpha_map = np.clip(alpha + 0.35 * border, 0.0, 0.85)[..., None]

        # Composite on Left image
        left_out = left_f.copy()
        left_out[y0:y1, x0:x1] = (1.0 - alpha_map) * left_out[y0:y1, x0:x1] + alpha_map * glass_rgb

        # Composite on Right image shifted horizontally by foreground glass disparity d_center
        shift_px = int(round(d_center))
        rx0 = x0 - shift_px
        rx1 = x1 - shift_px
        right_out = right_f.copy()
        vx0 = max(0, rx0)
        vx1 = min(w, rx1)
        if vx1 > vx0:
            gx0 = vx0 - rx0
            gx1 = gx0 + (vx1 - vx0)
            right_out[y0:y1, vx0:vx1] = (
                (1.0 - alpha_map[:, gx0:gx1]) * right_out[y0:y1, vx0:vx1]
                + alpha_map[:, gx0:gx1] * glass_rgb[:, gx0:gx1]
            )

        new_disp_bg = disp_bg.copy()
        new_disp_bg[y0:y1, x0:x1] = disp_fg[y0:y1, x0:x1]
        new_disp_fg = disp_fg.copy()
        new_disp_fg[y0:y1, x0:x1] = d_plane
        new_tom = tom_mask.copy()
        new_tom[y0:y1, x0:x1] = 2  # Transparent class

        return left_out, right_out, new_disp_fg, new_disp_bg, new_tom

    def __call__(
        self,
        left_u8: np.ndarray,
        right_u8: np.ndarray,
        disp: np.ndarray,
        tom_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, torch.Tensor]:
        h, w = disp.shape

        # Random spatial scale jitter (scale disparity by horizontal scale sx)
        sx = random.uniform(0.82, 1.15)
        sy = random.uniform(0.88, 1.15)
        new_w = max(self.crop_w, int(round(w * sx)))
        new_h = max(self.crop_h, int(round(h * sy)))
        actual_sx = float(new_w) / float(w)

        if new_w != w or new_h != h:
            left_u8 = _resize_rgb(left_u8, new_w, new_h)
            right_u8 = _resize_rgb(right_u8, new_w, new_h)
            disp = _resize_float_nearest(disp, new_w, new_h) * actual_sx
            if tom_mask is not None:
                tom_mask = _resize_mask_nearest(tom_mask, new_w, new_h)

        # Random crop to (crop_h, crop_w)
        ch, cw = self.crop_h, self.crop_w
        y0 = random.randint(0, new_h - ch)
        x0 = random.randint(0, new_w - cw)
        left_u8 = left_u8[y0 : y0 + ch, x0 : x0 + cw]
        right_u8 = right_u8[y0 : y0 + ch, x0 : x0 + cw]
        disp = disp[y0 : y0 + ch, x0 : x0 + cw]
        if tom_mask is not None:
            tom_mask = tom_mask[y0 : y0 + ch, x0 : x0 + cw]
        else:
            tom_mask = np.zeros((ch, cw), dtype=np.int64)

        left_f = left_u8.astype(np.float32) / 255.0
        right_f = right_u8.astype(np.float32) / 255.0

        # Asymmetric photometric jitter
        left_f = self._photometric_jitter(left_f)
        right_f = self._photometric_jitter(right_f)

        disp_bg = disp.copy()
        left_f, right_f, spec_mask, tom_mask = self._inject_dichromatic_specular(
            left_f, right_f, disp, tom_mask
        )
        left_f, right_f, disp, disp_bg, tom_mask = self._inject_transparent_pane(
            left_f, right_f, disp, disp_bg, tom_mask
        )

        # Clamp out-of-range disparities to 0 (invalid)
        disp = np.where((disp > 0.0) & (disp < self.max_disp), disp, 0.0).astype(np.float32)
        disp_bg = np.where((disp_bg > 0.0) & (disp_bg < self.max_disp), disp_bg, 0.0).astype(np.float32)
        normal = compute_analytical_normals(disp)

        return {
            "left": torch.from_numpy(left_f.transpose(2, 0, 1).copy()),
            "right": torch.from_numpy(right_f.transpose(2, 0, 1).copy()),
            "disp_gt": torch.from_numpy(disp[None, ...].copy()),
            "disp_bg_gt": torch.from_numpy(disp_bg[None, ...].copy()),
            "normal_gt": torch.from_numpy(normal.copy()),
            "tom_mask": torch.from_numpy(tom_mask[None, ...].copy()),
            "specular_gt": torch.from_numpy(spec_mask[None, ...].copy()),
        }
