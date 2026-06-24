"""
🔢 Gemini Image Select
Pick a single image out of an image batch by index (image 0, image 1, ...).

Pure local node — no API call. ComfyUI IMAGE tensors are (B, H, W, C), so a
"batch" of images is just the first dimension; this node slices one element out.

Version 1.0.0
"""

import torch
import traceback


class GeminiImageSelect:
    OOB_MODES = ["clamp", "wrap"]

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE", {
                    "tooltip": "An image batch. Index 0 is the first image, 1 the second, etc."
                }),
                "index": ("INT", {
                    "default": 0, "min": 0, "max": 4095, "step": 1,
                    "tooltip": "Which image to pick from the batch (image 0, image 1, ...)."
                }),
            },
            "optional": {
                "out_of_range": (s.OOB_MODES, {
                    "default": "clamp",
                    "tooltip": (
                        "What to do when index is past the end of the batch:\n"
                        "  clamp — return the last available image\n"
                        "  wrap  — wrap around (index 5 in a batch of 3 → image 2)"
                    )
                }),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "INT", "INT")
    RETURN_NAMES = ("image", "mask", "selected_index", "batch_size")
    FUNCTION = "select"
    OUTPUT_NODE = False
    CATEGORY = "AI/Image Analysis/Google"
    NODE_DISPLAY_NAME = "🔢 Gemini Image Select"

    @staticmethod
    def _valid_channel(c):
        """A real ComfyUI IMAGE has its channel last with 1 (gray), 3 (RGB) or 4 (RGBA)."""
        return c in (1, 3, 4)

    @classmethod
    def _to_image_batch(cls, images):
        """Normalize whatever we're handed into a standard (B, H, W, C) float batch.

        Different upstream nodes hand images out in non-standard layouts. We coerce
        the common ones so the 'list' of images always ends up along dim 0:
          • (B, H, W, C)      standard channel-last  → unchanged
          • (B, C, H, W)      channel-first          → permuted to channel-last
          • (1, N, H, W)      frame-stacked grayscale→ (N, H, W) → (N, H, W, 3)
          • (H, W, C)         single image           → (1, H, W, C)
          • (N, H, W)         grayscale batch        → (N, H, W, 3)
        """
        v = cls._valid_channel

        if images.ndim == 4:
            if v(images.shape[-1]):
                return images, "standard (B,H,W,C)"
            if v(images.shape[1]):
                return images.permute(0, 2, 3, 1).contiguous(), "channel-first (B,C,H,W)"
            if images.shape[0] == 1:
                # (1, N, H, W): N frames packed in dim 1, no channel → gray → RGB.
                frames = images[0]
                return frames.unsqueeze(-1).repeat(1, 1, 1, 3), "frame-stacked (1,N,H,W)"

        if images.ndim == 3:
            if v(images.shape[-1]):
                return images.unsqueeze(0), "single image (H,W,C)"
            # (N, H, W) grayscale batch → RGB.
            return images.unsqueeze(-1).repeat(1, 1, 1, 3), "grayscale batch (N,H,W)"

        # Unknown layout — leave it alone and let downstream report.
        return images, f"unrecognized ndim={images.ndim}"

    def select(self, images, index, out_of_range="clamp"):
        try:
            images, layout = self._to_image_batch(images)
            if layout != "standard (B,H,W,C)":
                print(f"ℹ️  Image Select: normalized input → {layout}, now {tuple(images.shape)}")

            batch_size = images.shape[0]
            idx = int(index)

            if idx < 0 or idx >= batch_size:
                if out_of_range == "wrap":
                    resolved = idx % batch_size
                else:  # clamp
                    resolved = max(0, min(idx, batch_size - 1))
                print(f"ℹ️  Image Select: index {idx} out of range for batch of "
                      f"{batch_size} → {out_of_range} to {resolved}")
            else:
                resolved = idx

            # Keep the batch dimension: (1, H, W, C) so downstream nodes get an IMAGE.
            selected = images[resolved:resolved + 1]

            # Also expose it as a MASK (B, H, W). For real RGB images we use luminance;
            # for your mask images (gray, all channels equal) this just lifts the white
            # area straight back out as a 0..1 alpha.
            if selected.shape[-1] >= 3:
                r, g, b = selected[..., 0], selected[..., 1], selected[..., 2]
                mask = (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 1.0)
            else:
                mask = selected[..., 0].clamp(0.0, 1.0)

            print(f"🔢 Image Select: picked image {resolved} of {batch_size} "
                  f"→ image {tuple(selected.shape)}, mask {tuple(mask.shape)}")
            return (selected, mask, resolved, batch_size)

        except Exception as e:
            print(f"❌ Image Select error: {e}")
            print(traceback.format_exc())
            # Safe fallback: pass the input through as a batch of 1, empty mask.
            fallback = images if images.ndim == 4 else images.unsqueeze(0)
            empty_mask = torch.zeros((fallback.shape[0], fallback.shape[1], fallback.shape[2]),
                                     dtype=torch.float32)
            return (fallback, empty_mask, 0, int(fallback.shape[0]))


NODE_CLASS_MAPPINGS = {
    "GeminiImageSelect": GeminiImageSelect
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GeminiImageSelect": "🔢 Gemini Image Select"
}

__version__ = "1.0.0"
print(f"🔢 Gemini Image Select Node v{__version__} loaded!")
