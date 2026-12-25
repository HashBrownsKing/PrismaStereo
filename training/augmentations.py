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
        enable_mirror_compositing: bool = False,
        enable_dark_glass_compositing: bool = False,
        enable_occ_erasing: bool = False,
        p_specular: float = 0.40,
        p_transparent: float = 0.30,
        p_mirror: float = 0.25,
        p_dark_glass: float = 0.28,
        p_border_mirror: float = 0.0,
        p_erasing: float = 0.40,
        scale_x_range: Tuple[float, float] = (0.82, 1.15),
        scale_y_range: Tuple[float, float] = (0.88, 1.15),
        unlabeled_tom_ignore: bool = False,
    ) -> None:
        self.crop_h = crop_h
        self.crop_w = crop_w
        self.max_disp = max_disp
        self.enable_specular_synth = enable_specular_synth
        self.enable_transparent_compositing = enable_transparent_compositing
        self.enable_mirror_compositing = enable_mirror_compositing
        self.enable_dark_glass_compositing = enable_dark_glass_compositing
        self.enable_occ_erasing = enable_occ_erasing
        self.p_specular = p_specular
        self.p_transparent = p_transparent
        self.p_mirror = p_mirror
        self.p_dark_glass = p_dark_glass
        self.p_border_mirror = p_border_mirror
        self.p_erasing = p_erasing
        self.scale_x_range = scale_x_range
        self.scale_y_range = scale_y_range
        self.unlabeled_tom_ignore = unlabeled_tom_ignore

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
            tom_mask = np.where((spec_mask > 0.5) & ((tom_mask == 0) | (tom_mask == -100)), 1, tom_mask)
        return left_f, right_f, spec_mask, tom_mask

    def _inject_transparent_pane(
        self,
        left_f: np.ndarray,
        right_f: np.ndarray,
        disp_fg: np.ndarray,
        disp_bg: np.ndarray,
        tom_mask: np.ndarray,
        fs_disp: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Online physical transparent dual-layer compositing: I = alpha*I_glass + (1-alpha)*I_bg."""
        if not self.enable_transparent_compositing or random.random() > self.p_transparent:
            return left_f, right_f, disp_fg, disp_bg, tom_mask, fs_disp

        h, w = disp_fg.shape
        pw = random.randint(int(0.18 * w), int(0.45 * w))
        ph = random.randint(int(0.22 * h), int(0.55 * h))
        x0 = random.randint(int(0.15 * w), max(int(0.15 * w), w - pw - 8))
        y0 = random.randint(8, max(8, h - ph - 8))
        x1, y1 = x0 + pw, y0 + ph

        roi_bg = disp_fg[y0:y1, x0:x1]
        valid_roi = roi_bg[roi_bg > 0.0]
        if valid_roi.size < 64:
            return left_f, right_f, disp_fg, disp_bg, tom_mask, fs_disp

        bg_p85 = float(np.percentile(valid_roi, 85))
        d_center = min(self.max_disp - 12.0, bg_p85 + random.uniform(12.0, 38.0))
        if d_center <= bg_p85 + 6.0 or d_center >= self.max_disp - 4.0:
            return left_f, right_f, disp_fg, disp_bg, tom_mask, fs_disp

        sx = random.uniform(-0.08, 0.08)
        sy = random.uniform(-0.06, 0.06)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d_plane = np.clip(
            d_center + sx * (xx - 0.5 * (x0 + x1)) + sy * (yy - 0.5 * (y0 + y1)),
            bg_p85 + 4.0,
            self.max_disp - 2.0,
        )

        alpha = random.uniform(0.20, 0.48)
        glass_tint = np.array(
            [random.uniform(0.75, 0.95), random.uniform(0.82, 0.98), random.uniform(0.85, 1.0)],
            dtype=np.float32,
        ).reshape(1, 1, 3)
        grad_sheen = 0.65 + 0.35 * np.sin((xx - x0) * 0.04 + (yy - y0) * 0.03)
        glass_rgb = np.clip(glass_tint * grad_sheen[..., None], 0.0, 1.0)

        border = np.zeros((ph, pw), dtype=np.float32)
        border[:4, :] = 1.0
        border[-4:, :] = 1.0
        border[:, :4] = 1.0
        border[:, -4:] = 1.0
        alpha_map = np.clip(alpha + 0.35 * border, 0.0, 0.85)[..., None]

        left_out = left_f.copy()
        left_out[y0:y1, x0:x1] = (1.0 - alpha_map) * left_out[y0:y1, x0:x1] + alpha_map * glass_rgb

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
        new_fs = fs_disp.copy() if fs_disp is not None else None
        if new_fs is not None:
            new_fs[y0:y1, x0:x1] = 0.0

        return left_out, right_out, new_disp_fg, new_disp_bg, new_tom, new_fs

    def _inject_mirror_pane(
        self,
        left_f: np.ndarray,
        right_f: np.ndarray,
        disp_fg: np.ndarray,
        disp_bg: np.ndarray,
        tom_mask: np.ndarray,
        fs_disp: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Virtual-Stereo Mirror Pane Synthesis: crisp reflected virtual texture at far disparity d_virt << d_plane."""
        if not self.enable_mirror_compositing or random.random() > self.p_mirror:
            return left_f, right_f, disp_fg, disp_bg, tom_mask, fs_disp

        h, w = disp_fg.shape
        pw = random.randint(int(0.18 * w), int(0.46 * w))
        ph = random.randint(int(0.25 * h), int(0.62 * h))
        touch_vertical_border = self.p_border_mirror > 0.0 and random.random() < self.p_border_mirror
        if touch_vertical_border:
            # Bedroom-style full-height wardrobe mirror reaching top and/or bottom image border!
            mode = random.choice(["both", "top", "bottom"])
            x0 = random.randint(int(0.18 * w), max(int(0.18 * w), w - pw - 20))
            if mode == "both":
                y0, y1 = 0, h
            elif mode == "top":
                y0, y1 = 0, random.randint(int(0.55 * h), h)
            else:
                y0, y1 = random.randint(0, int(0.45 * h)), h
            ph = y1 - y0
        else:
            x0 = random.randint(int(0.16 * w), max(int(0.16 * w), w - pw - 16))
            y0 = random.randint(12, max(12, h - ph - 12))
            y1 = y0 + ph
        x1 = x0 + pw

        roi = disp_fg[y0:y1, x0:x1]
        valid_roi = roi[roi > 0.0]
        if valid_roi.size < 64:
            return left_f, right_f, disp_fg, disp_bg, tom_mask, fs_disp

        # Anchor mirror plane near the surrounding wall/frame disparity (or slightly proud of it)
        base_d = float(np.percentile(valid_roi, 70))
        d_center = float(np.clip(base_d + random.uniform(4.0, 26.0), 18.0, self.max_disp - 12.0))
        d_virt = float(np.clip(d_center * random.uniform(0.18, 0.52), 2.0, d_center - 12.0))
        if d_center - d_virt < 10.0:
            return left_f, right_f, disp_fg, disp_bg, tom_mask, fs_disp

        sx = random.uniform(-0.07, 0.07)
        sy = random.uniform(-0.05, 0.05)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d_plane = np.clip(
            d_center + sx * (xx - 0.5 * (x0 + x1)) + sy * (yy - 0.5 * (y0 + y1)),
            d_virt + 6.0,
            self.max_disp - 2.0,
        )

        # Sample a horizontally flipped patch from the scene as crisp virtual reflected room content
        src_x0 = random.randint(0, max(0, w - pw))
        src_y0 = random.randint(0, max(0, h - ph))
        virt_rgb = left_f[src_y0 : src_y0 + ph, src_x0 : src_x0 + pw][:, ::-1, :].copy()
        mirror_tint = np.array(
            [random.uniform(0.88, 1.0), random.uniform(0.92, 1.0), random.uniform(0.94, 1.0)],
            dtype=np.float32,
        ).reshape(1, 1, 3)
        virt_rgb = np.clip(virt_rgb * mirror_tint * random.uniform(0.85, 1.05), 0.0, 1.0)

        frame_color = np.array(
            [random.uniform(0.15, 0.85), random.uniform(0.15, 0.85), random.uniform(0.15, 0.85)],
            dtype=np.float32,
        ).reshape(1, 1, 3)
        bw = 4
        top_bw = 0 if (touch_vertical_border and y0 == 0) else bw
        bot_bw = 0 if (touch_vertical_border and y1 == h) else bw

        # Composite Left view: solid frame (only on non-border sides) + interior virtual reflection
        left_out = left_f.copy()
        left_out[y0:y1, x0:x1] = frame_color
        left_out[y0 + top_bw : y1 - bot_bw, x0 + bw : x1 - bw] = virt_rgb[top_bw : ph - bot_bw, bw : pw - bw]

        # Composite Right view: frame at true d_center, interior reflected texture shifted by far d_virt
        right_out = right_f.copy()
        shift_frame = int(round(d_center))
        rx0 = x0 - shift_frame
        rx1 = x1 - shift_frame
        vx0 = max(0, rx0)
        vx1 = min(w, rx1)
        if vx1 > vx0:
            right_out[y0:y1, vx0:vx1] = frame_color

            ivx0 = max(0, rx0 + bw)
            ivx1 = min(w, rx1 - bw)
            if ivx1 > ivx0:
                delta_shift = int(round(d_center - d_virt))
                cols = np.arange(ivx0, ivx1) - rx0
                src_cols = np.clip(cols - delta_shift, 0, pw - 1)
                right_out[y0 + top_bw : y1 - bot_bw, ivx0:ivx1] = virt_rgb[top_bw : ph - bot_bw, src_cols]

        new_disp_fg = disp_fg.copy()
        new_disp_fg[y0:y1, x0:x1] = d_plane
        new_disp_bg = disp_bg.copy()
        new_disp_bg[y0:y1, x0:x1] = d_virt
        new_tom = tom_mask.copy()
        # Keep frame sides as Lambertian anchor (0), interior (including open top/bottom edges) as Mirror (3)
        new_tom[y0:y1, x0:x1] = 0
        new_tom[y0 + top_bw : y1 - bot_bw, x0 + bw : x1 - bw] = 3
        new_fs = fs_disp.copy() if fs_disp is not None else None
        if new_fs is not None:
            new_fs[y0:y1, x0:x1] = 0.0

        return left_out, right_out, new_disp_fg, new_disp_bg, new_tom, new_fs

    def _inject_dark_glass_pane(
        self,
        left_f: np.ndarray,
        right_f: np.ndarray,
        disp_fg: np.ndarray,
        disp_bg: np.ndarray,
        tom_mask: np.ndarray,
        fs_disp: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Oven2/TV-style dark smoked semi-transparent + semi-reflective glass door physical synthesis.

        Combines darkened transmitted interior (I_bg at original disparity) + faint virtual room reflection
        (I_refl at far virtual disparity d_virt) + dark metallic bezel/handle bar at true glass disparity d_plane.
        """
        if not self.enable_dark_glass_compositing or random.random() > self.p_dark_glass:
            return left_f, right_f, disp_fg, disp_bg, tom_mask, fs_disp

        h, w = disp_fg.shape
        pw = random.randint(int(0.24 * w), int(0.55 * w))
        ph = random.randint(int(0.30 * h), int(0.68 * h))
        x0 = random.randint(int(0.14 * w), max(int(0.14 * w), w - pw - 14))
        y0 = random.randint(8, max(8, h - ph - 8))
        x1, y1 = x0 + pw, y0 + ph

        roi = disp_fg[y0:y1, x0:x1]
        valid_roi = roi[roi > 0.0]
        if valid_roi.size < 64:
            return left_f, right_f, disp_fg, disp_bg, tom_mask, fs_disp

        bg_p85 = float(np.percentile(valid_roi, 85))
        d_center = min(self.max_disp - 12.0, bg_p85 + random.uniform(10.0, 34.0))
        if d_center <= bg_p85 + 5.0 or d_center >= self.max_disp - 4.0:
            return left_f, right_f, disp_fg, disp_bg, tom_mask, fs_disp

        d_virt = float(np.clip(d_center * random.uniform(0.20, 0.55), 2.0, d_center - 8.0))
        sx = random.uniform(-0.07, 0.07)
        sy = random.uniform(-0.05, 0.05)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d_plane = np.clip(
            d_center + sx * (xx - 0.5 * (x0 + x1)) + sy * (yy - 0.5 * (y0 + y1)),
            bg_p85 + 3.0,
            self.max_disp - 2.0,
        )

        # Dark smoked glass optical parameters: dimmed transmission + faint virtual reflection + dark tint
        tau_trans = random.uniform(0.12, 0.38)
        rho_refl = random.uniform(0.14, 0.36)
        dark_base = np.array(
            [random.uniform(0.02, 0.08), random.uniform(0.02, 0.08), random.uniform(0.03, 0.10)],
            dtype=np.float32,
        ).reshape(1, 1, 3)

        src_x0 = random.randint(0, max(0, w - pw))
        src_y0 = random.randint(0, max(0, h - ph))
        refl_rgb = left_f[src_y0 : src_y0 + ph, src_x0 : src_x0 + pw][:, ::-1, :].copy()

        # Subtle metallic bezel + optional horizontal oven handle bar at true foreground disparity
        bezel_color = np.array(
            [random.uniform(0.05, 0.25), random.uniform(0.05, 0.25), random.uniform(0.06, 0.28)],
            dtype=np.float32,
        ).reshape(1, 1, 3)
        bw = random.randint(4, 7)
        has_handle = random.random() < 0.60
        hy0 = y0 + bw + random.randint(4, max(5, ph // 6))
        hy1 = min(y1 - bw, hy0 + random.randint(4, 8))
        handle_color = np.array(
            [random.uniform(0.55, 0.85), random.uniform(0.55, 0.85), random.uniform(0.58, 0.88)],
            dtype=np.float32,
        ).reshape(1, 1, 3)

        left_out = left_f.copy()
        left_glass_l = np.clip(tau_trans * left_f[y0:y1, x0:x1] + rho_refl * refl_rgb + dark_base, 0.0, 1.0)
        left_out[y0:y1, x0:x1] = bezel_color
        left_out[y0 + bw : y1 - bw, x0 + bw : x1 - bw] = left_glass_l[bw : ph - bw, bw : pw - bw]
        if has_handle and hy1 > hy0:
            left_out[hy0:hy1, x0 + bw + 4 : x1 - bw - 4] = handle_color

        right_out = right_f.copy()
        shift_fg = int(round(d_center))
        rx0 = x0 - shift_fg
        rx1 = x1 - shift_fg
        vx0 = max(0, rx0)
        vx1 = min(w, rx1)
        if vx1 > vx0:
            right_out[y0:y1, vx0:vx1] = bezel_color
            ivx0 = max(0, rx0 + bw)
            ivx1 = min(w, rx1 - bw)
            if ivx1 > ivx0:
                delta_shift = int(round(d_center - d_virt))
                cols = np.arange(ivx0, ivx1) - rx0
                src_cols = np.clip(cols - delta_shift, 0, pw - 1)
                right_out[y0 + bw : y1 - bw, ivx0:ivx1] = np.clip(
                    tau_trans * right_f[y0 + bw : y1 - bw, ivx0:ivx1]
                    + rho_refl * refl_rgb[bw : ph - bw, src_cols]
                    + dark_base,
                    0.0,
                    1.0,
                )
            if has_handle and hy1 > hy0:
                hvx0 = max(0, rx0 + bw + 4)
                hvx1 = min(w, rx1 - bw - 4)
                if hvx1 > hvx0:
                    right_out[hy0:hy1, hvx0:hvx1] = handle_color

        new_disp_bg = disp_bg.copy()
        new_disp_bg[y0:y1, x0:x1] = disp_fg[y0:y1, x0:x1]
        new_disp_fg = disp_fg.copy()
        new_disp_fg[y0:y1, x0:x1] = d_plane
        new_tom = tom_mask.copy()
        new_tom[y0:y1, x0:x1] = 0
        new_tom[y0 + bw : y1 - bw, x0 + bw : x1 - bw] = 2  # Transparent / semi-reflective glass
        new_fs = fs_disp.copy() if fs_disp is not None else None
        if new_fs is not None:
            new_fs[y0:y1, x0:x1] = 0.0

        return left_out, right_out, new_disp_fg, new_disp_bg, new_tom, new_fs

    def _right_occlusion_erasing(self, right_f: np.ndarray) -> np.ndarray:
        """Asymmetric right-view random rectangle erasing for occlusion & ordinary-scene robustness."""
        if not self.enable_occ_erasing or random.random() > self.p_erasing:
            return right_f
        h, w, _ = right_f.shape
        out = right_f.copy()
        mean_rgb = out.mean(axis=(0, 1), keepdims=True)
        for _ in range(random.randint(1, 2)):
            eh = random.randint(24, min(72, h // 3))
            ew = random.randint(32, min(112, w // 4))
            ey0 = random.randint(0, max(0, h - eh))
            ex0 = random.randint(0, max(0, w - ew))
            out[ey0 : ey0 + eh, ex0 : ex0 + ew] = mean_rgb
        return out

    def __call__(
        self,
        left_u8: np.ndarray,
        right_u8: np.ndarray,
        disp: np.ndarray,
        tom_mask: Optional[np.ndarray] = None,
        fs_teacher_disp: Optional[np.ndarray] = None,
    ) -> Dict[str, torch.Tensor]:
        h, w = disp.shape

        # Random spatial scale jitter (scale disparity by horizontal scale sx)
        sx = random.uniform(self.scale_x_range[0], self.scale_x_range[1])
        sy = random.uniform(self.scale_y_range[0], self.scale_y_range[1])
        new_w = max(self.crop_w, int(round(w * sx)))
        new_h = max(self.crop_h, int(round(h * sy)))
        actual_sx = float(new_w) / float(w)

        if new_w != w or new_h != h:
            left_u8 = _resize_rgb(left_u8, new_w, new_h)
            right_u8 = _resize_rgb(right_u8, new_w, new_h)
            disp = _resize_float_nearest(disp, new_w, new_h) * actual_sx
            if tom_mask is not None:
                tom_mask = _resize_mask_nearest(tom_mask, new_w, new_h)
            if fs_teacher_disp is not None:
                fs_teacher_disp = _resize_float_nearest(fs_teacher_disp, new_w, new_h) * actual_sx

        # Random crop to (crop_h, crop_w)
        ch, cw = self.crop_h, self.crop_w
        y0 = random.randint(0, new_h - ch)
        x0 = random.randint(0, new_w - cw)
        left_u8 = left_u8[y0 : y0 + ch, x0 : x0 + cw]
        right_u8 = right_u8[y0 : y0 + ch, x0 : x0 + cw]
        disp = disp[y0 : y0 + ch, x0 : x0 + cw]
        if tom_mask is not None:
            tom_mask = tom_mask[y0 : y0 + ch, x0 : x0 + cw]
        elif self.unlabeled_tom_ignore:
            # Strict ignore_index (-100) for unlabeled datasets (prevents false Class-0 poisoning on indoor glass/mirrors!)
            tom_mask = np.full((ch, cw), -100, dtype=np.int64)
        else:
            tom_mask = np.zeros((ch, cw), dtype=np.int64)
        if fs_teacher_disp is not None:
            fs_teacher_disp = fs_teacher_disp[y0 : y0 + ch, x0 : x0 + cw]

        left_f = left_u8.astype(np.float32) / 255.0
        right_f = right_u8.astype(np.float32) / 255.0

        # Asymmetric photometric jitter
        left_f = self._photometric_jitter(left_f)
        right_f = self._photometric_jitter(right_f)

        disp_bg = disp.copy()
        left_f, right_f, spec_mask, tom_mask = self._inject_dichromatic_specular(
            left_f, right_f, disp, tom_mask
        )
        left_f, right_f, disp, disp_bg, tom_mask, fs_teacher_disp = self._inject_transparent_pane(
            left_f, right_f, disp, disp_bg, tom_mask, fs_teacher_disp
        )
        left_f, right_f, disp, disp_bg, tom_mask, fs_teacher_disp = self._inject_dark_glass_pane(
            left_f, right_f, disp, disp_bg, tom_mask, fs_teacher_disp
        )
        left_f, right_f, disp, disp_bg, tom_mask, fs_teacher_disp = self._inject_mirror_pane(
            left_f, right_f, disp, disp_bg, tom_mask, fs_teacher_disp
        )
        right_f = self._right_occlusion_erasing(right_f)

        # Clamp out-of-range disparities to 0 (invalid)
        disp = np.where((disp > 0.0) & (disp < self.max_disp), disp, 0.0).astype(np.float32)
        disp_bg = np.where((disp_bg > 0.0) & (disp_bg < self.max_disp), disp_bg, 0.0).astype(np.float32)
        if fs_teacher_disp is not None:
            fs_arr = np.where(
                np.isfinite(fs_teacher_disp) & (fs_teacher_disp > 0.0) & (fs_teacher_disp < self.max_disp),
                fs_teacher_disp,
                0.0,
            ).astype(np.float32)
        else:
            fs_arr = np.zeros((ch, cw), dtype=np.float32)

        normal = compute_analytical_normals(disp)

        return {
            "left": torch.from_numpy(left_f.transpose(2, 0, 1).copy()),
            "right": torch.from_numpy(right_f.transpose(2, 0, 1).copy()),
            "disp_gt": torch.from_numpy(disp[None, ...].copy()),
            "disp_bg_gt": torch.from_numpy(disp_bg[None, ...].copy()),
            "normal_gt": torch.from_numpy(normal.copy()),
            "tom_mask": torch.from_numpy(tom_mask[None, ...].copy()),
            "specular_gt": torch.from_numpy(spec_mask[None, ...].copy()),
            "fs_teacher_disp": torch.from_numpy(fs_arr[None, ...].copy()),
        }
