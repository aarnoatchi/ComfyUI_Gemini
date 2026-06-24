"""
🧩 Gemini Separate Mask Components
Split a mask into its individual contiguous (connected) blobs — one mask per blob.

A drop-in replacement for Masquerade's "Separate Mask Components", written to be:
  • fast    — single-pass labeling via scipy.ndimage.label (with a pure-torch fallback)
  • flexible— accepts MASK or IMAGE-shaped tensors, any batch size
  • useful  — area filtering, component sorting, and a colored preview of all blobs

Outputs a MASK batch where each item is one component (image 0 = first blob, etc.),
so you can pick one with the 🔢 Gemini Image Select node downstream.

Version 1.0.0
"""

import torch
import traceback

try:
    from scipy import ndimage as _ndimage
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


class GeminiSeparateMaskComponents:
    SORT_MODES = ["area_desc", "area_asc", "left_to_right", "top_to_bottom"]
    CONNECTIVITY = ["8", "4"]

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "mask": ("MASK", {
                    "tooltip": "A mask (black background, white blobs). Batched masks are all processed."
                }),
            },
            "optional": {
                "threshold": ("FLOAT", {
                    "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "A pixel counts as 'filled' when its value is above this. White=1, black=0."
                }),
                "connectivity": (s.CONNECTIVITY, {
                    "default": "8",
                    "tooltip": (
                        "Which neighbours join a blob:\n"
                        "  8 — includes diagonals (blobs touching at a corner merge)\n"
                        "  4 — only up/down/left/right (corner-touching blobs stay separate)"
                    )
                }),
                "min_area": ("INT", {
                    "default": 0, "min": 0, "max": 1_000_000_000, "step": 1,
                    "tooltip": "Discard components smaller than this many pixels (0 = keep all). Kills speckle noise."
                }),
                "max_components": ("INT", {
                    "default": 0, "min": 0, "max": 4096, "step": 1,
                    "tooltip": "Keep at most this many components after sorting (0 = keep all)."
                }),
                "sort_by": (s.SORT_MODES, {
                    "default": "area_desc",
                    "tooltip": (
                        "Order of the output masks:\n"
                        "  area_desc — biggest blob first (default)\n"
                        "  area_asc  — smallest first\n"
                        "  left_to_right / top_to_bottom — by centroid position"
                    )
                }),
            }
        }

    RETURN_TYPES = ("MASK", "IMAGE", "INT")
    RETURN_NAMES = ("masks", "colored_preview", "count")
    FUNCTION = "separate"
    OUTPUT_NODE = False
    CATEGORY = "AI/Image Analysis/Google"
    NODE_DISPLAY_NAME = "🧩 Gemini Separate Mask Components"

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _to_mask_batch(mask):
        """Coerce whatever we're handed into a (B, H, W) float mask batch in 0..1."""
        m = mask.float()
        if m.ndim == 2:                       # (H, W) -> (1, H, W)
            m = m.unsqueeze(0)
        elif m.ndim == 4:
            # (B, H, W, C) IMAGE-shaped → luminance to a single channel.
            if m.shape[-1] >= 3:
                r, g, b = m[..., 0], m[..., 1], m[..., 2]
                m = 0.299 * r + 0.587 * g + 0.114 * b
            else:
                m = m[..., 0]
        return m.clamp(0.0, 1.0)

    @staticmethod
    def _label_scipy(filled_2d, connectivity):
        """Connected-component labels for one (H, W) bool array. Returns (labels, n)."""
        import numpy as np
        structure = np.ones((3, 3), dtype=np.int8) if connectivity == "8" else None
        labels, n = _ndimage.label(filled_2d.cpu().numpy(), structure=structure)
        return torch.from_numpy(labels).to(filled_2d.device), n

    @staticmethod
    def _label_torch(filled_2d, connectivity):
        """Pure-torch fallback: iterative max-pool flood fill. Slower on large masks."""
        device = filled_2d.device
        H, W = filled_2d.shape
        thresholded = filled_2d.unsqueeze(0).unsqueeze(0)  # (1,1,H,W) bool
        comp = (torch.arange(H * W, device=device, dtype=torch.float32).reshape(1, 1, H, W) + 1)
        comp[~thresholded] = 0
        # 8-connectivity = full 3x3 kernel; 4-connectivity approximated by a 3x3 here too
        # (the torch path is a fallback; install scipy for exact 4-connectivity).
        while True:
            prev = comp
            comp = torch.nn.functional.max_pool2d(comp, kernel_size=3, stride=1, padding=1)
            comp[~thresholded] = 0
            if torch.equal(prev, comp):
                break
        comp = comp.reshape(H, W)
        # Re-number the surviving flood ids to 1..n.
        uniq = torch.unique(comp)
        uniq = uniq[uniq != 0]
        labels = torch.zeros_like(comp)
        for new_id, old_id in enumerate(uniq.tolist(), start=1):
            labels[comp == old_id] = new_id
        return labels.to(torch.int64), len(uniq)

    @staticmethod
    def _hsv_to_rgb(h, s, v):
        """Single HSV (0..1) → (r, g, b) in 0..1. Pure python, no deps."""
        i = int(h * 6.0)
        f = h * 6.0 - i
        p = v * (1.0 - s)
        q = v * (1.0 - f * s)
        t = v * (1.0 - (1.0 - f) * s)
        return [(v, t, p), (q, v, p), (p, v, t),
                (p, q, v), (t, p, v), (v, p, q)][i % 6]

    # ------------------------------------------------------------------- main

    def separate(self, mask, threshold=0.5, connectivity="8",
                 min_area=0, max_components=0, sort_by="area_desc"):
        try:
            m = self._to_mask_batch(mask)
            B, H, W = m.shape
            device = m.device

            if not _HAS_SCIPY:
                print("⚠️  Separate Mask Components: scipy not found — using slower torch "
                      "fallback. `pip install scipy` for a big speedup on large masks.")

            all_masks = []      # list of (H, W) float tensors, one per kept component
            sort_keys = []      # parallel list of sort values

            for b in range(B):
                filled = m[b] > float(threshold)
                if not filled.any():
                    continue

                if _HAS_SCIPY:
                    labels, n = self._label_scipy(filled, connectivity)
                else:
                    labels, n = self._label_torch(filled, connectivity)

                for label_id in range(1, n + 1):
                    region = labels == label_id
                    area = int(region.sum().item())
                    if area == 0 or area < int(min_area):
                        continue

                    # Carve out this blob, preserving the mask's soft values inside it.
                    comp_mask = torch.zeros((H, W), dtype=torch.float32, device=device)
                    comp_mask[region] = m[b][region]
                    all_masks.append(comp_mask)

                    ys, xs = torch.nonzero(region, as_tuple=True)
                    cy = ys.float().mean().item()
                    cx = xs.float().mean().item()
                    sort_keys.append({"area": area, "cx": cx, "cy": cy})

            count = len(all_masks)

            if count == 0:
                print("ℹ️  Separate Mask Components: no components found — returning empty mask.")
                empty = torch.zeros((1, H, W), dtype=torch.float32, device=device)
                preview = torch.zeros((1, H, W, 3), dtype=torch.float32, device=device)
                return (empty, preview, 0)

            # Order the components.
            order = list(range(count))
            if sort_by == "area_desc":
                order.sort(key=lambda i: -sort_keys[i]["area"])
            elif sort_by == "area_asc":
                order.sort(key=lambda i: sort_keys[i]["area"])
            elif sort_by == "left_to_right":
                order.sort(key=lambda i: sort_keys[i]["cx"])
            elif sort_by == "top_to_bottom":
                order.sort(key=lambda i: sort_keys[i]["cy"])

            if int(max_components) > 0:
                order = order[:int(max_components)]

            ordered_masks = [all_masks[i] for i in order]

            # Stack into a MASK batch (N, H, W).
            masks_out = torch.stack(ordered_masks, dim=0)

            # Build a single colored preview: each component a distinct hue on black.
            preview = torch.zeros((H, W, 3), dtype=torch.float32, device=device)
            for rank, cm in enumerate(ordered_masks):
                hue = (rank * 0.61803398875) % 1.0  # golden-ratio hue spread
                r, g, b_ = self._hsv_to_rgb(hue, 0.85, 1.0)
                color = torch.tensor([r, g, b_], dtype=torch.float32, device=device)
                alpha = cm.unsqueeze(-1)  # (H, W, 1)
                preview = preview * (1.0 - alpha) + color * alpha
            preview_out = preview.clamp(0.0, 1.0).unsqueeze(0)  # (1, H, W, 3)

            engine = "scipy" if _HAS_SCIPY else "torch-fallback"
            print(f"🧩 Separate Mask Components: found {count} component(s) "
                  f"({engine}, {connectivity}-conn), kept {len(ordered_masks)} "
                  f"→ masks {tuple(masks_out.shape)}")
            return (masks_out, preview_out, len(ordered_masks))

        except Exception as e:
            print(f"❌ Separate Mask Components error: {e}")
            print(traceback.format_exc())
            # Safe fallback: pass the input mask straight through as one component.
            fallback = self._to_mask_batch(mask)
            H, W = fallback.shape[-2], fallback.shape[-1]
            preview = torch.zeros((1, H, W, 3), dtype=torch.float32, device=fallback.device)
            return (fallback, preview, int(fallback.shape[0]))


NODE_CLASS_MAPPINGS = {
    "GeminiSeparateMaskComponents": GeminiSeparateMaskComponents
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GeminiSeparateMaskComponents": "🧩 Gemini Separate Mask Components"
}

__version__ = "1.0.0"
print(f"🧩 Gemini Separate Mask Components Node v{__version__} loaded!")
