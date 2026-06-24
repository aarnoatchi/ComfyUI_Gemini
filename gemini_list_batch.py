"""
🧺 Gemini List → Batch helpers

Two takes on the "I have an image LIST with mixed dimensions and want to keep
them" problem. comfyui_essentials' "Image List to Batch" resizes everything to
the first image's size because a real ComfyUI IMAGE batch is a single
[B, H, W, C] tensor — every slice MUST share H and W. You cannot stack images of
different sizes into one tensor; that's a hard constraint, not a node bug.

So there are exactly two honest ways to "keep" the original dimensions:

  1. 🧺 Gemini List → Batch (Padded)
     Make a valid batch WITHOUT scaling: paste every image onto a canvas sized
     to the largest H/W in the list. Pixels stay at native scale; smaller images
     just get a border. Output is a normal IMAGE batch other nodes can consume.

  2. 🧺 Gemini List Passthrough (keep dims)
     Don't make a batch at all. Flatten the input into a clean list of single
     images and emit it AS a list, so each image keeps its own exact dimensions.
     Feed this into nodes that iterate over a list (most do).

Version 1.0.0
"""

import torch
import traceback


def _flatten_to_images(images):
    """
    With INPUT_IS_LIST=True every input arrives as a Python list. Each element is
    itself an IMAGE tensor that may hold one or several images ([B, H, W, C], or a
    bare [H, W, C]). Return a flat list of [H, W, C] tensors.
    """
    out = []
    items = images if isinstance(images, list) else [images]
    for t in items:
        if t is None:
            continue
        if t.ndim == 3:                 # [H, W, C] — a single image
            out.append(t)
        elif t.ndim == 4:               # [B, H, W, C] — a batch, split it
            for i in range(t.shape[0]):
                out.append(t[i])
        else:
            raise ValueError(f"Unexpected IMAGE tensor with ndim={t.ndim}, shape={tuple(t.shape)}")
    return out


def _first(value, default):
    """INPUT_IS_LIST wraps scalar widgets in a list too — grab the first value."""
    if isinstance(value, list):
        return value[0] if value else default
    return value if value is not None else default


class GeminiListToBatchPadded:
    ALIGN_MODES = ["center", "top-left"]

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE", {
                    "tooltip": "An image LIST (mixed dimensions allowed)."
                }),
            },
            "optional": {
                "pad_color": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Border fill value. 0.0 = black, 1.0 = white."
                }),
                "align": (s.ALIGN_MODES, {
                    "default": "center",
                    "tooltip": "Where each image sits on the padded canvas."
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT", "INT")
    RETURN_NAMES = ("batch", "width", "height", "count")
    FUNCTION = "to_batch"
    OUTPUT_NODE = False
    INPUT_IS_LIST = True
    CATEGORY = "AI/Image Analysis/Google"
    NODE_DISPLAY_NAME = "🧺 Gemini List → Batch (Padded)"

    def to_batch(self, images, pad_color=0.0, align="center"):
        try:
            pad_color = float(_first(pad_color, 0.0))
            align = _first(align, "center")

            imgs = _flatten_to_images(images)
            if not imgs:
                raise ValueError("No images received.")

            max_h = max(img.shape[0] for img in imgs)
            max_w = max(img.shape[1] for img in imgs)
            channels = max(img.shape[2] for img in imgs)

            ref = imgs[0]
            out = []
            for img in imgs:
                h, w, c = img.shape
                # Match channel count if images differ (e.g. RGB vs RGBA).
                if c < channels:
                    pad_c = torch.ones((h, w, channels - c), dtype=img.dtype, device=img.device)
                    img = torch.cat([img, pad_c], dim=-1)
                    c = channels

                canvas = torch.full((max_h, max_w, c), pad_color,
                                    dtype=ref.dtype, device=ref.device)
                if align == "center":
                    y = (max_h - h) // 2
                    x = (max_w - w) // 2
                else:  # top-left
                    y, x = 0, 0
                canvas[y:y + h, x:x + w, :] = img.to(ref.dtype).to(ref.device)
                out.append(canvas)

            batch = torch.stack(out, dim=0)
            print(f"🧺 List → Batch (Padded): {len(out)} image(s) → batch "
                  f"{tuple(batch.shape)} (pad={pad_color}, align={align})")
            return (batch, max_w, max_h, len(out))

        except Exception as e:
            print(f"❌ List → Batch (Padded) error: {e}")
            print(traceback.format_exc())
            # Fallback: at least return the first image as a batch of 1.
            imgs = _flatten_to_images(images)
            first = imgs[0].unsqueeze(0) if imgs else torch.zeros((1, 64, 64, 3))
            return (first, int(first.shape[2]), int(first.shape[1]), int(first.shape[0]))


class GeminiListPassthrough:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE", {
                    "tooltip": "An image LIST. Each image keeps its own dimensions."
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images", "count")
    FUNCTION = "passthrough"
    OUTPUT_NODE = False
    INPUT_IS_LIST = True
    # 'images' is emitted as a LIST (each at native size); 'count' is a single INT.
    OUTPUT_IS_LIST = (True, False)
    CATEGORY = "AI/Image Analysis/Google"
    NODE_DISPLAY_NAME = "🧺 Gemini List Passthrough (keep dims)"

    def passthrough(self, images):
        try:
            imgs = _flatten_to_images(images)
            # Each element back to [1, H, W, C] so it's a valid single-image IMAGE.
            out_list = [img.unsqueeze(0) for img in imgs]
            print(f"🧺 List Passthrough: emitting {len(out_list)} image(s) as a list, "
                  f"dims preserved.")
            # 'count' has OUTPUT_IS_LIST=False → return the raw int, NOT a list.
            return (out_list, len(out_list))

        except Exception as e:
            print(f"❌ List Passthrough error: {e}")
            print(traceback.format_exc())
            imgs = _flatten_to_images(images)
            out_list = [img.unsqueeze(0) for img in imgs] or [torch.zeros((1, 64, 64, 3))]
            return (out_list, len(out_list))


class GeminiSelectImageFromList:
    """
    🔢 Pick one image out of an image LIST by index — keeping its native size.

    This is the list-aware replacement for batch selectors (essentials /
    Bjornulf_SelectImageFromList). Those need a uniform batch tensor and index its
    batch dimension, so they can't handle a list of mixed-dimension images. This
    node sets INPUT_IS_LIST=True, so ComfyUI hands it the WHOLE list at once; it
    returns exactly ONE image at that image's own dimensions (as a [1, H, W, C]
    IMAGE), never stacking the others together.
    """
    OOB_MODES = ["clamp", "wrap"]

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "images": ("IMAGE", {
                    "tooltip": "An image LIST (mixed dimensions allowed). Index 0 is the first."
                }),
                "index": ("INT", {
                    "default": 0, "min": 0, "max": 4095, "step": 1,
                    "tooltip": "Which image to pick from the list (image 0, image 1, ...)."
                }),
            },
            "optional": {
                "out_of_range": (s.OOB_MODES, {
                    "default": "clamp",
                    "tooltip": (
                        "When index is past the end of the list:\n"
                        "  clamp — return the last available image\n"
                        "  wrap  — wrap around (index 5 in a list of 3 → image 2)"
                    )
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT")
    RETURN_NAMES = ("selected_image", "selected_index", "count")
    FUNCTION = "select"
    OUTPUT_NODE = False
    INPUT_IS_LIST = True
    # All outputs are single values (one image, two ints) — NOT lists.
    OUTPUT_IS_LIST = (False, False, False)
    CATEGORY = "AI/Image Analysis/Google"
    NODE_DISPLAY_NAME = "🔢 Gemini Select Image From List"

    def select(self, images, index, out_of_range="clamp"):
        try:
            idx = int(_first(index, 0))
            mode = _first(out_of_range, "clamp")

            imgs = _flatten_to_images(images)   # flat list of [H, W, C]
            count = len(imgs)
            if count == 0:
                raise ValueError("No images received.")

            if idx < 0 or idx >= count:
                resolved = (idx % count) if mode == "wrap" else max(0, min(idx, count - 1))
                print(f"ℹ️  Select From List: index {idx} out of range for list of "
                      f"{count} → {mode} to {resolved}")
            else:
                resolved = idx

            # Return ONE image at its native dimensions as a [1, H, W, C] IMAGE.
            selected = imgs[resolved].unsqueeze(0)
            print(f"🔢 Select From List: picked image {resolved} of {count} "
                  f"→ {tuple(selected.shape)} (native size preserved)")
            return (selected, resolved, count)

        except Exception as e:
            print(f"❌ Select From List error: {e}")
            print(traceback.format_exc())
            imgs = _flatten_to_images(images)
            fallback = imgs[0].unsqueeze(0) if imgs else torch.zeros((1, 64, 64, 3))
            return (fallback, 0, len(imgs))


NODE_CLASS_MAPPINGS = {
    "GeminiListToBatchPadded": GeminiListToBatchPadded,
    "GeminiListPassthrough": GeminiListPassthrough,
    "GeminiSelectImageFromList": GeminiSelectImageFromList,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GeminiListToBatchPadded": "🧺 Gemini List → Batch (Padded)",
    "GeminiListPassthrough": "🧺 Gemini List Passthrough (keep dims)",
    "GeminiSelectImageFromList": "🔢 Gemini Select Image From List",
}

__version__ = "1.0.0"
print(f"🧺 Gemini List/Batch helpers v{__version__} loaded!")
