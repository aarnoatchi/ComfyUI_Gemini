"""
✂️ Gemini Garment Auto Crop
Remove the empty backdrop around a garment, cropping the image down to the garment.

Built for studio-style product shots: a garment centred on a near-uniform light
backdrop (with soft shadows). It estimates the background colour from the image
border, finds every pixel that differs from it, cleans the result up, and crops to
the garment's bounding box — adding an optional margin.

Detection runs on a downscaled copy (these images can be 8000+ px), then the crop
is applied to the full-resolution input, so it stays fast no matter the size.

Version 1.0.0
"""

import torch
import torch.nn.functional as F
import numpy as np
import traceback

try:
    from scipy import ndimage as _ndimage
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


class GeminiGarmentAutoCrop:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "A garment photographed on a fairly uniform light backdrop."
                }),
            },
            "optional": {
                "bg_tolerance": ("FLOAT", {
                    "default": 0.09, "min": 0.01, "max": 1.0, "step": 0.005,
                    "tooltip": "How close to the backdrop colour a pixel must be to count as background. The backdrop is flood-filled inward from the edges; whatever it can't reach is the garment. Raise it if bits of garment leak away (light garment on light backdrop); lower it if backdrop texture/shadow gets kept."
                }),
                "padding": ("FLOAT", {
                    "default": 0.02, "min": 0.0, "max": 0.5, "step": 0.005,
                    "tooltip": "Margin kept around the garment, as a fraction of its longer side. 0.02 = ~2% breathing room."
                }),
                "border_sample": ("FLOAT", {
                    "default": 0.04, "min": 0.005, "max": 0.25, "step": 0.005,
                    "tooltip": "How thick a frame around the edge to sample for the backdrop colour. Keep small so the garment never gets sampled."
                }),
                "close_gaps": ("INT", {
                    "default": 8, "min": 0, "max": 64, "step": 1,
                    "tooltip": "Bridge texture/logo gaps in the garment so it reads as one solid region before cropping (detection-scale px)."
                }),
                "ignore_border_objects": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Ignore anything that touches the image edge — removes dark backdrop borders / vignette frames so they don't blow up the crop. Auto-disabled if it would erase the whole subject (garment fills the frame)."
                }),
                "min_object_size": ("FLOAT", {
                    "default": 0.10, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Discard detected objects smaller than this fraction of the biggest one — removes the colour-matching chart, hang tags and clutter. 0 = keep every piece (use for light garments that fragment into scattered logos/trim)."
                }),
                "detection_size": ("INT", {
                    "default": 1024, "min": 128, "max": 4096, "step": 64,
                    "tooltip": "Longest side used for detection. The crop itself is always full resolution."
                }),
                "min_coverage": ("FLOAT", {
                    "default": 0.01, "min": 0.0, "max": 1.0, "step": 0.005,
                    "tooltip": "Safety net: if the detected garment covers less than this fraction of the image, assume detection failed and return the image uncropped."
                }),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "INT", "INT", "INT", "INT")
    RETURN_NAMES = ("cropped_image", "cropped_mask", "x", "y", "width", "height")
    FUNCTION = "crop"
    OUTPUT_NODE = False
    CATEGORY = "AI/Image Analysis/Google"
    NODE_DISPLAY_NAME = "✂️ Gemini Garment Auto Crop"

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _to_rgb_batch_first(image):
        """Return the first frame of an IMAGE as (H, W, 3) float 0..1."""
        t = image.float()
        if t.ndim == 4 and t.shape[-1] not in (1, 3, 4) and t.shape[1] in (1, 3, 4):
            t = t.permute(0, 2, 3, 1)
        if t.ndim == 4:
            t = t[0]
        if t.ndim == 2:
            t = t.unsqueeze(-1)
        c = t.shape[-1]
        if c == 1:
            t = t.repeat(1, 1, 3)
        elif c != 3:
            t = t[..., :3]
        return t.clamp(0.0, 1.0)

    @staticmethod
    def _border_ids(labels):
        """Set of component ids that touch any image edge (label 0 excluded)."""
        ids = set(np.unique(np.concatenate(
            [labels[0], labels[-1], labels[:, 0], labels[:, -1]])))
        ids.discard(0)
        return ids

    @classmethod
    def _detect_mask(cls, rgb_small, bg_tolerance, border_sample, close_gaps,
                     ignore_border_objects, min_object_size):
        """Detect the garment on a small (h, w, 3) numpy frame. Returns a bool (h, w) mask.

        Strategy:
          1. Flood-fill the backdrop INWARD from the border — backdrop-coloured pixels
             reachable from the edge are background; the rest is candidate foreground.
             (This isolates even a white garment on white, because the soft shadow
             ringing it breaks the flood — a plain colour threshold can't do that.)
          2. Drop foreground objects that touch the image edge — kills dark backdrop
             borders / vignette frames that would otherwise blow up the crop.
          3. Close small gaps and fill holes so the garment reads as one solid blob.
          4. Drop objects much smaller than the biggest — kills the colour-matching
             chart, hang tags and clutter, leaving just the garment.
        """
        h, w, _ = rgb_small.shape
        bw = max(2, int(min(h, w) * border_sample))
        frame = np.concatenate([
            rgb_small[:bw].reshape(-1, 3), rgb_small[-bw:].reshape(-1, 3),
            rgb_small[:, :bw].reshape(-1, 3), rgb_small[:, -bw:].reshape(-1, 3),
        ])
        bg = np.median(frame, axis=0)
        dist = np.abs(rgb_small - bg).max(axis=2)

        if not _HAS_SCIPY:
            # Crude fallback: anything far enough from the backdrop colour is garment.
            return dist > max(float(bg_tolerance), 0.05)

        bg_like = dist < float(bg_tolerance)
        # Background = backdrop-coloured regions connected to the border.
        lbl, _ = _ndimage.label(bg_like)
        background = np.isin(lbl, list(cls._border_ids(lbl)))
        fg = ~background

        # Decide which foreground objects to keep. Runs BEFORE filling holes so a
        # frame loop can't enclose the whole image.
        #   • Thin border frames / vignettes (touch the edge, span most of the image,
        #     but barely filled) are dropped outright — even when they out-area the
        #     garment (a dark 3-sided frame can).
        #   • The largest of the *remaining* objects is the garment and is always kept,
        #     even if a shadow tendril makes it touch the edge.
        #   • Of the rest, drop edge-touching bits and objects much smaller than the
        #     garment (colour chart, hang tags, specks).
        lblf, nf = _ndimage.label(fg)
        if nf > 1:
            areas = np.bincount(lblf.ravel())
            areas[0] = 0
            border = cls._border_ids(lblf)
            slices = _ndimage.find_objects(lblf)

            frame_like = set()
            if ignore_border_objects:
                for i in border:
                    sl = slices[i - 1]
                    if sl is None:
                        continue
                    bh = sl[0].stop - sl[0].start
                    bw_ = sl[1].stop - sl[1].start
                    spans = bw_ > 0.85 * w and bh > 0.85 * h
                    fill = areas[i] / max(1, bh * bw_)
                    if spans and fill < 0.35:        # big, edge-hugging, mostly hollow → a frame
                        frame_like.add(i)

            candidates = [i for i in range(1, nf + 1) if areas[i] > 0 and i not in frame_like]
            if candidates:
                largest = max(candidates, key=lambda i: areas[i])
                biggest_area = int(areas[largest])
                keep_ids = [largest]
                for i in candidates:
                    if i == largest:
                        continue
                    if float(min_object_size) > 0 and areas[i] < float(min_object_size) * biggest_area:
                        continue
                    if ignore_border_objects and i in border:
                        continue
                    keep_ids.append(i)
                fg = np.isin(lblf, keep_ids)

        # Tidy: bridge small gaps, fill enclosed holes.
        if close_gaps > 0:
            k = int(close_gaps)
            fg = _ndimage.binary_closing(fg, structure=np.ones((k, k), dtype=bool))
        fg = _ndimage.binary_fill_holes(fg)
        return fg

    # ------------------------------------------------------------------- main

    def crop(self, image, bg_tolerance=0.09, padding=0.02, border_sample=0.04,
             close_gaps=8, ignore_border_objects=True, min_object_size=0.10,
             detection_size=1024, min_coverage=0.01):
        try:
            rgb = self._to_rgb_batch_first(image)         # (H, W, 3) full res
            H, W, _ = rgb.shape
            device = rgb.device

            if not _HAS_SCIPY:
                print("⚠️  Garment Auto Crop: scipy not found — detection is cruder. "
                      "`pip install scipy` recommended.")

            # Downscale for detection.
            longest = max(H, W)
            scale = float(detection_size) / longest if longest > detection_size else 1.0
            if scale < 1.0:
                sh, sw = max(1, int(round(H * scale))), max(1, int(round(W * scale)))
                small = F.interpolate(rgb.permute(2, 0, 1).unsqueeze(0), size=(sh, sw),
                                      mode='bilinear', align_corners=False).squeeze(0).permute(1, 2, 0)
            else:
                small = rgb
                sh, sw = H, W

            small_np = small.detach().cpu().numpy()
            fg = self._detect_mask(small_np, bg_tolerance, border_sample, int(close_gaps),
                                   ignore_border_objects, min_object_size)
            coverage = float(fg.mean())

            # Adaptive low-contrast recovery. A light garment on a light backdrop is
            # missed at the normal tolerance — detection collapses to just a logo or the
            # colour-matching chart, so the crop lands on the wrong thing. The tell-tale:
            # the detected area is small, but balloons at a lower tolerance once the
            # garment's faint body crosses the threshold.
            #
            # Different garments need different tolerances (a pale tee shows up at ~0.045,
            # a near-white jersey only at ~0.03), so we step the tolerance DOWN and stop
            # at the first level that yields a substantial garment — but bail out if the
            # area explodes (the backdrop itself is leaking in). Colour garments skip this
            # whole path (their normal coverage is already high), so they stay tight.
            if coverage < 0.20:
                SUBSTANTIAL, EXPLODE = 0.15, 0.60
                best_fg, best_cov = None, 0.0
                for mult in (0.50, 0.42, 0.36, 0.31):
                    retry_tol = max(0.025, float(bg_tolerance) * mult)
                    fg_try = self._detect_mask(small_np, retry_tol, border_sample, int(close_gaps),
                                               ignore_border_objects, min_object_size)
                    cov_try = float(fg_try.mean())
                    if cov_try > EXPLODE:           # backdrop leaking in — keep the last good one
                        break
                    best_fg, best_cov, best_tol = fg_try, cov_try, retry_tol
                    if cov_try >= SUBSTANTIAL:       # found the garment — stop stepping down
                        break
                if best_fg is not None and best_cov >= float(min_coverage) \
                        and best_cov >= 4.0 * max(coverage, 0.002):
                    print(f"ℹ️  Garment Auto Crop: low-contrast garment — retried at "
                          f"bg_tolerance={best_tol:.3f} (coverage {coverage*100:.2f}% "
                          f"→ {best_cov*100:.1f}%).")
                    fg = best_fg
                    coverage = best_cov

            if coverage < float(min_coverage) or not fg.any():
                print(f"ℹ️  Garment Auto Crop: detected region too small ({coverage*100:.2f}%) "
                      f"— returning image uncropped. Try lowering bg_tolerance.")
                full_img = rgb.unsqueeze(0)
                full_mask = torch.ones((1, H, W), dtype=torch.float32, device=device)
                return (full_img, full_mask, 0, 0, W, H)

            # Bounding box on the detection-scale mask.
            ys, xs = np.nonzero(fg)
            sy0, sy1 = ys.min(), ys.max() + 1
            sx0, sx1 = xs.min(), xs.max() + 1

            # Map back to full resolution.
            inv = 1.0 / scale
            x0 = int(np.floor(sx0 * inv)); y0 = int(np.floor(sy0 * inv))
            x1 = int(np.ceil(sx1 * inv));  y1 = int(np.ceil(sy1 * inv))

            # Apply padding (fraction of the longer crop side).
            pad = int(round(float(padding) * max(x1 - x0, y1 - y0)))
            x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
            x1 = min(W, x1 + pad); y1 = min(H, y1 + pad)

            cw, ch = x1 - x0, y1 - y0
            if cw <= 0 or ch <= 0:
                print("ℹ️  Garment Auto Crop: degenerate crop — returning original.")
                return (rgb.unsqueeze(0), torch.ones((1, H, W), device=device), 0, 0, W, H)

            # Crop the full-res image.
            cropped = rgb[y0:y1, x0:x1, :]

            # Upscale the detection mask to full res, then crop it to match.
            mask_small = torch.from_numpy(fg.astype(np.float32)).to(device).unsqueeze(0).unsqueeze(0)
            mask_full = F.interpolate(mask_small, size=(H, W), mode='nearest').squeeze(0).squeeze(0)
            cropped_mask = mask_full[y0:y1, x0:x1]

            print(f"✂️ Garment Auto Crop: {W}x{H} → {cw}x{ch} "
                  f"(removed {100*(1 - (cw*ch)/(W*H)):.1f}% area) at ({x0},{y0}); "
                  f"garment coverage {coverage*100:.1f}%")

            return (cropped.unsqueeze(0), cropped_mask.unsqueeze(0), x0, y0, cw, ch)

        except Exception as e:
            print(f"❌ Garment Auto Crop error: {e}")
            print(traceback.format_exc())
            ref = image if image.ndim == 4 else image.unsqueeze(0)
            H, W = ref.shape[1], ref.shape[2]
            full_mask = torch.ones((1, H, W), dtype=torch.float32)
            return (ref, full_mask, 0, 0, W, H)


NODE_CLASS_MAPPINGS = {
    "GeminiGarmentAutoCrop": GeminiGarmentAutoCrop
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GeminiGarmentAutoCrop": "✂️ Gemini Garment Auto Crop"
}

__version__ = "1.0.0"
print(f"✂️ Gemini Garment Auto Crop Node v{__version__} loaded!")
