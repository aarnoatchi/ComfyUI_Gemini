"""
✏️ Gemini Draw Diff Mask
Detect what was drawn on top of an image by comparing it to the clean original,
and return that drawn region as a mask.

Use case: you have a clean image and a copy with a shape scribbled on it (a red
circle, an arrow, a highlight — any color). This node diffs the two, finds the
changed pixels (the drawing), and outputs a mask. With fill_region on, an outlined
shape becomes a solid filled mask of its interior — ideal for marking an inpaint area.

Version 1.0.0
"""

import torch
import torch.nn.functional as F
import traceback

try:
    from scipy import ndimage as _ndimage
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


class GeminiDrawDiffMask:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "clean_image": ("IMAGE", {
                    "tooltip": "The original, un-drawn image."
                }),
                "drawn_image": ("IMAGE", {
                    "tooltip": "The same image with a shape/mark drawn on it. Must be the same picture."
                }),
            },
            "optional": {
                "threshold": ("FLOAT", {
                    "default": 0.10, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "How different a pixel must be to count as 'drawn'. Lower = more sensitive. Raise it if JPEG noise leaks through."
                }),
                "fill_region": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "ON: fill the area enclosed by the drawing (outline → solid). OFF: keep just the strokes."
                }),
                "close_gaps": ("INT", {
                    "default": 3, "min": 0, "max": 128, "step": 1,
                    "tooltip": "Bridge small breaks in the outline (in px) before filling, so an imperfect circle still fills. Only used when fill_region is ON."
                }),
                "min_area": ("INT", {
                    "default": 16, "min": 0, "max": 1_000_000, "step": 1,
                    "tooltip": "Remove diff specks smaller than this many pixels (compression noise, stray dots)."
                }),
                "grow": ("INT", {
                    "default": 0, "min": 0, "max": 256, "step": 1,
                    "tooltip": "Expand the final mask outward by N px (e.g. to cover the drawn line itself when filling)."
                }),
                "feather": ("INT", {
                    "default": 0, "min": 0, "max": 256, "step": 1,
                    "tooltip": "Soften the final mask edge by N px (Gaussian)."
                }),
            }
        }

    RETURN_TYPES = ("MASK", "MASK", "IMAGE")
    RETURN_NAMES = ("mask", "strokes", "preview")
    FUNCTION = "diff"
    OUTPUT_NODE = False
    CATEGORY = "AI/Image Analysis/Google"
    NODE_DISPLAY_NAME = "✏️ Gemini Draw Diff Mask"

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _to_rgb(img):
        """Normalize an IMAGE-ish tensor to a single (H, W, 3) float frame (first in batch)."""
        t = img.float()
        # Channel-first (B,C,H,W) → channel-last.
        if t.ndim == 4 and t.shape[-1] not in (1, 3, 4) and t.shape[1] in (1, 3, 4):
            t = t.permute(0, 2, 3, 1)
        if t.ndim == 4:
            t = t[0]                          # take first frame → (H, W, C)
        if t.ndim == 2:                       # (H, W) gray → (H, W, 1)
            t = t.unsqueeze(-1)
        c = t.shape[-1]
        if c == 1:
            t = t.repeat(1, 1, 3)
        elif c == 4:
            t = t[..., :3]
        elif c != 3:
            t = t[..., :3]
        return t.clamp(0.0, 1.0)

    @staticmethod
    def _dilate(mask2d, r):
        if r <= 0:
            return mask2d
        k = 2 * r + 1
        x = mask2d.unsqueeze(0).unsqueeze(0)
        return F.max_pool2d(x, kernel_size=k, stride=1, padding=r).squeeze(0).squeeze(0)

    @staticmethod
    def _erode(mask2d, r):
        if r <= 0:
            return mask2d
        k = 2 * r + 1
        x = (-mask2d).unsqueeze(0).unsqueeze(0)
        return (-F.max_pool2d(x, kernel_size=k, stride=1, padding=r)).squeeze(0).squeeze(0)

    @staticmethod
    def _gaussian_blur(mask2d, r):
        if r <= 0:
            return mask2d
        sigma = max(r / 2.0, 0.5)
        k = 2 * r + 1
        device = mask2d.device
        xs = torch.arange(k, device=device, dtype=torch.float32) - r
        kern = torch.exp(-(xs ** 2) / (2.0 * sigma ** 2))
        kern = kern / kern.sum()
        a = mask2d.unsqueeze(0).unsqueeze(0)
        a = F.conv2d(a, kern.view(1, 1, 1, k), padding=(0, r))
        a = F.conv2d(a, kern.view(1, 1, k, 1), padding=(r, 0))
        return a.squeeze(0).squeeze(0).clamp(0.0, 1.0)

    @classmethod
    def _remove_small(cls, binary_2d, min_area):
        """Drop connected components smaller than min_area pixels."""
        if min_area <= 0:
            return binary_2d
        if _HAS_SCIPY:
            import numpy as np
            structure = np.ones((3, 3), dtype=np.int8)
            labels, n = _ndimage.label(binary_2d.cpu().numpy(), structure=structure)
            if n == 0:
                return binary_2d
            counts = np.bincount(labels.ravel())
            keep = np.isin(labels, np.nonzero(counts >= min_area)[0])
            keep[labels == 0] = False
            return torch.from_numpy(keep).to(binary_2d.device).float()
        return binary_2d  # without scipy we skip speckle removal

    @classmethod
    def _fill_holes(cls, binary_2d):
        """Fill regions enclosed by the strokes (outline → solid)."""
        if _HAS_SCIPY:
            filled = _ndimage.binary_fill_holes(binary_2d.cpu().numpy() > 0.5)
            return torch.from_numpy(filled).to(binary_2d.device).float()
        # Fallback: flood the background inward from the borders; holes are whatever
        # the flood can't reach and isn't already a stroke.
        bg = (binary_2d <= 0.5)
        reach = torch.zeros_like(binary_2d)
        reach[0, :] = bg[0, :].float()
        reach[-1, :] = bg[-1, :].float()
        reach[:, 0] = bg[:, 0].float()
        reach[:, -1] = bg[:, -1].float()
        bg_f = bg.float()
        while True:
            prev = reach
            grown = cls._dilate(reach, 1) * bg_f
            reach = torch.maximum(reach, grown)
            if torch.equal(prev, reach):
                break
        holes = (bg_f - reach).clamp(0.0, 1.0)
        return torch.maximum(binary_2d, holes)

    # ------------------------------------------------------------------- main

    def diff(self, clean_image, drawn_image, threshold=0.10, fill_region=True,
             close_gaps=3, min_area=16, grow=0, feather=0):
        try:
            clean = self._to_rgb(clean_image)
            drawn = self._to_rgb(drawn_image)
            device = drawn.device
            clean = clean.to(device)

            # Align sizes if the two differ (resize clean to the drawn frame).
            if clean.shape[:2] != drawn.shape[:2]:
                H, W = drawn.shape[0], drawn.shape[1]
                clean = F.interpolate(
                    clean.permute(2, 0, 1).unsqueeze(0), size=(H, W),
                    mode='bilinear', align_corners=False
                ).squeeze(0).permute(1, 2, 0)
                print(f"ℹ️  Draw Diff: resized clean image to drawn size {W}x{H}.")

            H, W, _ = drawn.shape

            # Per-pixel difference: largest absolute change across the 3 channels.
            diff_map = (drawn - clean).abs().amax(dim=-1)        # (H, W) in 0..1
            strokes = (diff_map > float(threshold)).float()

            # Remove speckle noise.
            strokes = self._remove_small(strokes, int(min_area))

            stroke_count = int(strokes.sum().item())
            if stroke_count == 0:
                print("ℹ️  Draw Diff: no difference detected above threshold — empty mask. "
                      "Try lowering the threshold.")

            # Build the output mask.
            mask = strokes
            if fill_region and stroke_count > 0:
                g = int(close_gaps)
                sealed = self._dilate(strokes, g) if g > 0 else strokes
                filled = self._fill_holes((sealed > 0.5).float())
                # Undo the gap-closing dilation so the mask hugs the real shape.
                mask = self._erode(filled, g) if g > 0 else filled
                # Make sure the original strokes stay inside the mask.
                mask = torch.maximum(mask, strokes)

            # Optional final grow + feather.
            if int(grow) > 0:
                mask = self._dilate(mask, int(grow))
            mask = mask.clamp(0.0, 1.0)
            if int(feather) > 0:
                mask = self._gaussian_blur(mask, int(feather))

            # Preview: drawn image with the mask tinted green so you can verify coverage.
            tint = torch.tensor([0.0, 1.0, 0.0], device=device)
            alpha = (mask * 0.5).unsqueeze(-1)
            preview = (drawn * (1.0 - alpha) + tint * alpha).clamp(0.0, 1.0)

            mask_out = mask.unsqueeze(0)                  # (1, H, W)
            strokes_out = strokes.clamp(0.0, 1.0).unsqueeze(0)
            preview_out = preview.unsqueeze(0)            # (1, H, W, 3)

            coverage = 100.0 * mask.gt(0.5).float().mean().item()
            print(f"✏️ Draw Diff: threshold={threshold}, fill={fill_region} → "
                  f"mask covers {coverage:.2f}% of the image "
                  f"({'scipy' if _HAS_SCIPY else 'torch-fallback'})")
            return (mask_out, strokes_out, preview_out)

        except Exception as e:
            print(f"❌ Draw Diff error: {e}")
            print(traceback.format_exc())
            ref = drawn_image if drawn_image.ndim == 4 else drawn_image.unsqueeze(0)
            H, W = ref.shape[1], ref.shape[2]
            empty = torch.zeros((1, H, W), dtype=torch.float32)
            preview = ref[..., :3] if ref.shape[-1] >= 3 else ref
            return (empty, empty, preview)


NODE_CLASS_MAPPINGS = {
    "GeminiDrawDiffMask": GeminiDrawDiffMask
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GeminiDrawDiffMask": "✏️ Gemini Draw Diff Mask"
}

__version__ = "1.0.0"
print(f"✏️ Gemini Draw Diff Mask Node v{__version__} loaded!")
