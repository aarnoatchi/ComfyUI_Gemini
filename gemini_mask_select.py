"""
🎚️ Gemini Mask Select
Pick a single mask out of a mask batch by index (mask 0, mask 1, ...).

The MASK counterpart to 🔢 Gemini Image Select — handy for grabbing one blob from
the batch produced by 🧩 Gemini Separate Mask Components. ComfyUI MASK tensors are
(B, H, W); this node slices one element out along the batch dimension.

Version 1.0.0
"""

import torch
import traceback


class GeminiMaskSelect:
    OOB_MODES = ["clamp", "wrap"]

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "masks": ("MASK", {
                    "tooltip": "A mask batch. Index 0 is the first mask, 1 the second, etc."
                }),
                "index": ("INT", {
                    "default": 0, "min": 0, "max": 4095, "step": 1,
                    "tooltip": "Which mask to pick from the batch (mask 0, mask 1, ...)."
                }),
            },
            "optional": {
                "out_of_range": (s.OOB_MODES, {
                    "default": "clamp",
                    "tooltip": (
                        "What to do when index is past the end of the batch:\n"
                        "  clamp — return the last available mask\n"
                        "  wrap  — wrap around (index 5 in a batch of 3 → mask 2)"
                    )
                }),
            }
        }

    RETURN_TYPES = ("MASK", "IMAGE", "INT", "INT")
    RETURN_NAMES = ("mask", "preview", "selected_index", "batch_size")
    FUNCTION = "select"
    OUTPUT_NODE = False
    CATEGORY = "AI/Image Analysis/Google"
    NODE_DISPLAY_NAME = "🎚️ Gemini Mask Select"

    @staticmethod
    def _to_mask_batch(masks):
        """Coerce whatever we're handed into a (B, H, W) float mask batch in 0..1."""
        m = masks.float()
        if m.ndim == 2:                        # (H, W) -> (1, H, W)
            m = m.unsqueeze(0)
        elif m.ndim == 4:
            # (B, H, W, C) IMAGE-shaped → collapse to a single channel via luminance.
            if m.shape[-1] >= 3:
                r, g, b = m[..., 0], m[..., 1], m[..., 2]
                m = 0.299 * r + 0.587 * g + 0.114 * b
            else:
                m = m[..., 0]
        return m.clamp(0.0, 1.0)

    def select(self, masks, index, out_of_range="clamp"):
        try:
            masks = self._to_mask_batch(masks)

            batch_size = masks.shape[0]
            idx = int(index)

            if idx < 0 or idx >= batch_size:
                if out_of_range == "wrap":
                    resolved = idx % batch_size
                else:  # clamp
                    resolved = max(0, min(idx, batch_size - 1))
                print(f"ℹ️  Mask Select: index {idx} out of range for batch of "
                      f"{batch_size} → {out_of_range} to {resolved}")
            else:
                resolved = idx

            # Keep the batch dimension: (1, H, W) so downstream nodes get a MASK.
            selected = masks[resolved:resolved + 1]

            # Also expose it as a viewable IMAGE (white-on-black RGB).
            preview = selected.unsqueeze(-1).repeat(1, 1, 1, 3)

            print(f"🎚️ Mask Select: picked mask {resolved} of {batch_size} "
                  f"→ mask {tuple(selected.shape)}")
            return (selected, preview, resolved, batch_size)

        except Exception as e:
            print(f"❌ Mask Select error: {e}")
            print(traceback.format_exc())
            # Safe fallback: pass the input through as a batch of 1.
            fallback = self._to_mask_batch(masks)
            preview = fallback.unsqueeze(-1).repeat(1, 1, 1, 3)
            return (fallback, preview, 0, int(fallback.shape[0]))


NODE_CLASS_MAPPINGS = {
    "GeminiMaskSelect": GeminiMaskSelect
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GeminiMaskSelect": "🎚️ Gemini Mask Select"
}

__version__ = "1.0.0"
print(f"🎚️ Gemini Mask Select Node v{__version__} loaded!")
