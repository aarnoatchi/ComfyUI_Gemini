"""
🎭 Gemini Mask Resize
Round / Euclidean grow + shrink + feather for ComfyUI MASK tensors.

Why this node exists when ComfyUI ships GrowMask:
  • Default GrowMask iterates a 4-neighbour kernel N times → L1 (Manhattan)
    distance, which makes the expansion diamond-shaped at large N.
  • This node uses scipy's Euclidean distance transform: ONE pass per mask,
    threshold at the target radius. Result is round (follows the silhouette)
    and runs in O(W·H) regardless of expansion size — a 500-pixel grow takes
    the same time as a 5-pixel grow.
  • Each mask in the batch is processed independently so a person + a car
    (or any per-detection batch from the segmentation/detection nodes) each
    grow/shrink around their own contour.

Version 1.0.0
"""

import hashlib
import numpy as np
import torch
import torch.nn.functional as F

try:
    from scipy.ndimage import distance_transform_edt
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("⚠️  scipy missing — Mask Resize will fall back to a slower iterative path "
          "with square (Chebyshev) expansion instead of round (Euclidean). "
          "`pip install scipy` to fix.")


def _hash_inputs(**kwargs) -> str:
    h = hashlib.sha1()
    for k in sorted(kwargs.keys()):
        v = kwargs[k]
        h.update(f"{k}=".encode())
        if hasattr(v, 'cpu') and hasattr(v, 'numpy'):
            try:
                arr = v.cpu().numpy()
                h.update(str(arr.shape).encode())
                h.update(arr.tobytes())
                continue
            except Exception:
                pass
        h.update(repr(v).encode())
    return h.hexdigest()


class GeminiMaskResize:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "mask": ("MASK", {
                    "tooltip": "Mask batch (B, H, W). Each mask is grown/shrunk independently around its own silhouette."
                }),
            },
            "optional": {
                "expand_pixels": ("INT", {
                    "default": 0, "min": -2048, "max": 2048, "step": 1,
                    "tooltip": "Grow (+) or shrink (-) the mask by N pixels uniformly. Uses Euclidean distance — "
                               "the expansion is round, follows the silhouette, and runs in constant time regardless of N."
                }),
                "feather_pixels": ("INT", {
                    "default": 0, "min": 0, "max": 512, "step": 1,
                    "tooltip": "Soft edge applied AFTER expand/shrink. Separable Gaussian via 1D conv — much faster than 2D blur."
                }),
            }
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "resize_mask"
    OUTPUT_NODE = False
    CATEGORY = "AI/Image Analysis/Google"
    NODE_DISPLAY_NAME = "🎭 Gemini Mask Resize"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return _hash_inputs(**kwargs)

    # ---------------------------------------------------------------- helpers

    @staticmethod
    def _gaussian_blur_2d(alpha_2d: torch.Tensor, radius: int) -> torch.Tensor:
        """Separable Gaussian blur via two 1D conv2d passes."""
        if radius <= 0:
            return alpha_2d
        sigma = max(radius / 2.0, 0.5)
        k = 2 * radius + 1
        device = alpha_2d.device
        x = torch.arange(k, device=device, dtype=torch.float32) - radius
        kernel_1d = torch.exp(-(x ** 2) / (2.0 * sigma ** 2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kh = kernel_1d.view(1, 1, 1, k)
        kv = kernel_1d.view(1, 1, k, 1)
        a = alpha_2d.unsqueeze(0).unsqueeze(0)
        a = F.conv2d(a, kh, padding=(0, radius))
        a = F.conv2d(a, kv, padding=(radius, 0))
        return a.squeeze(0).squeeze(0).clamp(0.0, 1.0)

    @staticmethod
    def _resize_one_scipy(mask_2d_bool: np.ndarray, expand: int) -> np.ndarray:
        """Euclidean grow/shrink via scipy distance transform — round shape, O(W·H)."""
        if expand == 0:
            return mask_2d_bool.astype(np.float32)

        if expand > 0:
            # distance_transform_edt(input) returns distance from each TRUE pixel
            # to the nearest FALSE pixel. For grow, invert the mask so we measure
            # how far each non-mask pixel is from the nearest mask pixel, then
            # threshold at the desired radius.
            inverted = ~mask_2d_bool
            if not inverted.any():
                return np.ones_like(mask_2d_bool, dtype=np.float32)  # already saturated
            dist = distance_transform_edt(inverted)
            return (dist <= expand).astype(np.float32)

        # expand < 0 → erode: keep only pixels deeper than |expand| inside the mask.
        if not mask_2d_bool.any():
            return np.zeros_like(mask_2d_bool, dtype=np.float32)
        dist = distance_transform_edt(mask_2d_bool)
        return (dist > abs(expand)).astype(np.float32)

    @staticmethod
    def _resize_one_torch_fallback(mask_2d: torch.Tensor, expand: int) -> torch.Tensor:
        """Iterative dilation/erosion via 3×3 max-pool. Square (Chebyshev) shape, slower."""
        if expand == 0:
            return mask_2d.float()
        m = (mask_2d > 0.5).float().unsqueeze(0).unsqueeze(0)
        if expand > 0:
            for _ in range(expand):
                m = F.max_pool2d(m, kernel_size=3, stride=1, padding=1)
        else:
            inv = 1.0 - m
            for _ in range(abs(expand)):
                inv = F.max_pool2d(inv, kernel_size=3, stride=1, padding=1)
            m = 1.0 - inv
        return m.squeeze(0).squeeze(0).clamp(0.0, 1.0)

    # ----------------------------------------------------------------- main

    def resize_mask(self, mask, expand_pixels=0, feather_pixels=0):
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        B, H, W = mask.shape
        device = mask.device
        expand = int(expand_pixels)
        feather = int(feather_pixels)

        out = []
        for i in range(B):
            m_2d = mask[i]
            if HAS_SCIPY:
                m_bool = (m_2d.detach().cpu().numpy() > 0.5)
                resized_np = self._resize_one_scipy(m_bool, expand)
                m_new = torch.from_numpy(resized_np).to(device)
            else:
                m_new = self._resize_one_torch_fallback(m_2d, expand)

            if feather > 0:
                m_new = self._gaussian_blur_2d(m_new, feather)

            out.append(m_new.clamp(0.0, 1.0))

        out_tensor = torch.stack(out, dim=0)
        algo = "Euclidean (scipy)" if HAS_SCIPY else "Chebyshev (torch fallback)"
        print(f"🎭 Mask Resize: B={B} {H}x{W}, expand={expand} feather={feather} [{algo}]")
        return (out_tensor,)


class GeminiMaskCrop:
    """Crop an image into N segments — one per mask in a MASK batch.

    Each segment is the image's content inside that mask's tight bounding box
    (with optional padding for context). All segments are padded with black to a
    common (max_H, max_W) so the result is a valid ComfyUI IMAGE batch tensor.
    Per-crop silhouette alphas + bbox metadata are also returned so downstream
    nodes (e.g. Mask Stitch) can re-place each refined segment precisely.

    Built to pair with the segmentation / detection nodes' `masks` output:
      Detection → masks → Mask Crop → [refine each segment] → Mask Stitch.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "Original full-resolution image. Single-batch (1, H, W, 3); batch[0] is used."
                }),
                "masks": ("MASK", {
                    "tooltip": "Batched masks (N, H, W). One image segment is cropped per mask."
                }),
            },
            "optional": {
                "bbox_padding": ("INT", {
                    "default": 0, "min": 0, "max": 512, "step": 1,
                    "tooltip": "Pixels of context to include around each mask's tight bbox before cropping."
                }),
                "apply_mask": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "If true, zero pixels outside the silhouette within each crop. "
                               "Default False keeps the bbox tile intact — most refinement models want surrounding context."
                }),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "IMAGE", "MASK")
    RETURN_NAMES = ("cropped_images", "cropped_alphas", "bbox_info",
                    "images_list", "alphas_list")
    # Last two outputs are lists — each entry is one crop at its NATIVE size,
    # no black padding. ComfyUI auto-iterates downstream nodes over the list.
    OUTPUT_IS_LIST = (False, False, False, True, True)
    FUNCTION = "crop"
    OUTPUT_NODE = False
    CATEGORY = "AI/Image Analysis/Google"
    NODE_DISPLAY_NAME = "🎭 Gemini Mask Crop"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return _hash_inputs(**kwargs)

    def crop(self, image, masks, bbox_padding=0, apply_mask=False):
        import json

        # --- normalize shapes ---------------------------------------------------
        img = image[0] if image.ndim == 4 else image      # (H, W, C)
        H, W, C = img.shape
        device = img.device

        if masks.ndim == 2:
            masks = masks.unsqueeze(0)
        N = masks.shape[0]

        if masks.shape[1:] != (H, W):
            masks = torch.nn.functional.interpolate(
                masks.unsqueeze(1).float(), size=(H, W),
                mode='bilinear', align_corners=False
            ).squeeze(1)
            print(f"📐 Resized masks to image resolution {H}x{W}")

        masks = masks.clamp(0.0, 1.0)
        pad = max(0, int(bbox_padding))

        # --- pass 1: compute bbox and extract each crop at NATIVE size --------
        # We compute everything once at native size, then derive both the
        # padded batch and the native list from this single source of truth.
        crops = []  # list of (img_native HWC | None, alpha_native HW | None, bbox_dict | None)
        max_h = 0
        max_w = 0
        for i in range(N):
            m_bool = masks[i] > 0.5
            if not m_bool.any():
                crops.append((None, None, None))
                continue
            ys, xs = torch.nonzero(m_bool, as_tuple=True)
            y0 = max(0, ys.min().item() - pad)
            x0 = max(0, xs.min().item() - pad)
            y1 = min(H, ys.max().item() + 1 + pad)
            x1 = min(W, xs.max().item() + 1 + pad)
            ch, cw = y1 - y0, x1 - x0

            crop_img = img[y0:y1, x0:x1]
            crop_alpha = masks[i][y0:y1, x0:x1]
            if apply_mask:
                crop_img = crop_img * crop_alpha.unsqueeze(-1)

            crops.append((crop_img, crop_alpha,
                          {"y0": y0, "x0": x0, "y1": y1, "x1": x1, "h": ch, "w": cw}))
            max_h = max(max_h, ch)
            max_w = max(max_w, cw)

        # No usable masks → minimal valid fallback for both output styles.
        if max_h == 0 or max_w == 0:
            print("ℹ️  Mask Crop: no usable masks — returning single black tile.")
            blank_img = torch.zeros((1, 64, 64, C), dtype=image.dtype, device=device)
            blank_alpha = torch.zeros((1, 64, 64), dtype=torch.float32, device=device)
            return (blank_img, blank_alpha, json.dumps([]),
                    [blank_img], [blank_alpha])

        # --- pass 2: build padded batch + native list + metadata --------------
        padded_imgs   = []
        padded_alphas = []
        list_imgs     = []
        list_alphas   = []
        bbox_meta     = []
        for i, (crop_img, crop_alpha, bbox) in enumerate(crops):
            tile_img   = torch.zeros((max_h, max_w, C), dtype=img.dtype, device=device)
            tile_alpha = torch.zeros((max_h, max_w),    dtype=torch.float32, device=device)

            if bbox is None:
                padded_imgs.append(tile_img)
                padded_alphas.append(tile_alpha)
                # Native list: 1×1 placeholder so the index aligns with the padded batch.
                list_imgs.append(torch.zeros((1, 1, 1, C), dtype=img.dtype, device=device))
                list_alphas.append(torch.zeros((1, 1, 1),  dtype=torch.float32, device=device))
                bbox_meta.append({"index": i, "empty": True})
                continue

            ch, cw = bbox["h"], bbox["w"]
            tile_img[:ch, :cw]   = crop_img
            tile_alpha[:ch, :cw] = crop_alpha
            padded_imgs.append(tile_img)
            padded_alphas.append(tile_alpha)

            # ComfyUI list elements are individual IMAGE/MASK tensors with B=1.
            list_imgs.append(crop_img.unsqueeze(0))         # (1, ch, cw, C)
            list_alphas.append(crop_alpha.unsqueeze(0))     # (1, ch, cw)
            bbox_meta.append({"index": i, **bbox, "padded_to": [max_h, max_w]})

        cropped_images = torch.stack(padded_imgs,   dim=0)   # (N, max_h, max_w, C)
        cropped_alphas = torch.stack(padded_alphas, dim=0)   # (N, max_h, max_w)
        info_json = json.dumps(bbox_meta, indent=2)

        valid = sum(1 for b in bbox_meta if not b.get("empty", False))
        sizes = [(t.shape[1], t.shape[2]) for t in list_imgs]  # (H, W) per list entry
        print(f"✂️  Mask Crop: {valid}/{N} non-empty crops | "
              f"padded batch {tuple(cropped_images.shape)} | "
              f"native list sizes {sizes} | apply_mask={apply_mask} padding={pad}px")

        return (cropped_images, cropped_alphas, info_json, list_imgs, list_alphas)


class GeminiMaskCropResize:
    """Crop an image into N segments (one per mask) AND resize each to a fixed
    canvas — all inside ONE node, returning a normal IMAGE batch.

    This is the headless-safe fusion of three nodes that are commonly chained:
        GeminiMaskCrop.images_list (a list)  →  ImageResize (keep_proportion='pad')
                                             →  ImageListToBatch  →  IMAGE batch

    Why it exists:
      • GeminiMaskCrop emits its per-crop output as a ComfyUI *list* (OUTPUT_IS_LIST).
        Inside the running ComfyUI server the engine auto-iterates that list through
        the downstream Resize node. But workflow-to-Python exporters do NOT replicate
        that auto-iteration, so the raw `list` reaches Resize and explodes with
        `'list' object has no attribute 'shape'`.
      • By doing crop + per-crop resize + batch internally, this node never emits a
        list. Each crop is still resized at its NATIVE size first (so its own aspect
        ratio is preserved, exactly like keep_proportion='pad'), then padded to the
        common target and stacked. The single output is a plain (N, H, W, C) batch —
        identical behaviour in the GUI and in exported Python.

    Drop-in replacement for the [Mask Crop → ImageResizeKJv2(pad) → ImageListToBatch+]
    span. GeminiMaskCrop is left untouched for workflows that rely on its list output.
    """

    # Methods supported directly by torch.nn.functional.interpolate.
    UPSCALE_METHODS = ["nearest-exact", "bilinear", "bicubic", "area"]

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "Original full-resolution image. Single-batch (1, H, W, 3); batch[0] is used."
                }),
                "masks": ("MASK", {
                    "tooltip": "Batched masks (N, H, W). One image segment is cropped + resized per mask."
                }),
            },
            "optional": {
                "target_width": ("INT", {
                    "default": 2048, "min": 1, "max": 8192, "step": 1,
                    "tooltip": "Width of the output canvas each crop is fitted into (aspect preserved, padded)."
                }),
                "target_height": ("INT", {
                    "default": 2048, "min": 1, "max": 8192, "step": 1,
                    "tooltip": "Height of the output canvas each crop is fitted into (aspect preserved, padded)."
                }),
                "upscale_method": (s.UPSCALE_METHODS, {
                    "default": "nearest-exact",
                    "tooltip": "Interpolation used when resizing each crop to the target canvas."
                }),
                "pad_color": ("STRING", {
                    "default": "0, 0, 0",
                    "tooltip": "RGB 0-255 fill for the padding around each fitted crop, e.g. '0, 0, 0' for black."
                }),
                "divisible_by": ("INT", {
                    "default": 2, "min": 1, "max": 256, "step": 1,
                    "tooltip": "Round the target canvas down to a multiple of this (matches ImageResizeKJv2)."
                }),
                "bbox_padding": ("INT", {
                    "default": 0, "min": 0, "max": 512, "step": 1,
                    "tooltip": "Pixels of context to include around each mask's tight bbox before cropping."
                }),
                "apply_mask": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "If true, zero pixels outside the silhouette within each crop before resizing. "
                               "Default False keeps the bbox tile intact — most refinement models want context."
                }),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("cropped_batch", "cropped_alphas", "bbox_info")
    OUTPUT_NODE = False
    FUNCTION = "crop_resize"
    CATEGORY = "AI/Image Analysis/Google"
    NODE_DISPLAY_NAME = "🎭 Gemini Mask Crop & Resize"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return _hash_inputs(**kwargs)

    # ---------------------------------------------------------------- helpers

    @staticmethod
    def _parse_pad_color(spec: str, channels: int, device, dtype) -> torch.Tensor:
        """'r, g, b' (0-255) → a (channels,) fill tensor in 0..1."""
        try:
            parts = [float(x.strip()) for x in str(spec).split(",") if x.strip() != ""]
        except Exception:
            parts = []
        if not parts:
            parts = [0.0, 0.0, 0.0]
        if len(parts) == 1:
            parts = parts * 3
        while len(parts) < 3:
            parts.append(0.0)
        rgb = torch.tensor(parts[:3], device=device, dtype=dtype) / 255.0
        if channels == 1:
            return rgb.mean().view(1)
        col = torch.zeros(channels, device=device, dtype=dtype)
        col[:min(3, channels)] = rgb[:min(3, channels)]
        return col

    @classmethod
    def _resize_pad(cls, img_hwc: torch.Tensor, target_h: int, target_w: int,
                    method: str, pad_value: torch.Tensor) -> torch.Tensor:
        """Aspect-preserving resize of (H, W, C) to fit inside target, then center-pad.

        Mirrors ImageResizeKJv2's keep_proportion='pad' with crop_position='center'.
        """
        h, w, c = img_hwc.shape
        scale = min(target_w / w, target_h / h)
        new_w = min(target_w, max(1, int(round(w * scale))))
        new_h = min(target_h, max(1, int(round(h * scale))))

        chw = img_hwc.permute(2, 0, 1).unsqueeze(0).float()
        if method in ("nearest-exact", "area"):
            resized = F.interpolate(chw, size=(new_h, new_w), mode=method)
        else:  # bilinear / bicubic
            resized = F.interpolate(chw, size=(new_h, new_w), mode=method, align_corners=False)
        resized = resized.squeeze(0).permute(1, 2, 0).to(img_hwc.dtype)  # (new_h, new_w, C)

        canvas = pad_value.view(1, 1, c).expand(target_h, target_w, c).clone()
        y0 = (target_h - new_h) // 2
        x0 = (target_w - new_w) // 2
        canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
        return canvas

    # ----------------------------------------------------------------- main

    def crop_resize(self, image, masks, target_width=2048, target_height=2048,
                    upscale_method="nearest-exact", pad_color="0, 0, 0",
                    divisible_by=2, bbox_padding=0, apply_mask=False):
        import json

        img = image[0] if image.ndim == 4 else image      # (H, W, C)
        H, W, C = img.shape
        device = img.device
        dtype = img.dtype

        if masks.ndim == 2:
            masks = masks.unsqueeze(0)
        N = masks.shape[0]

        if masks.shape[1:] != (H, W):
            masks = torch.nn.functional.interpolate(
                masks.unsqueeze(1).float(), size=(H, W),
                mode='bilinear', align_corners=False
            ).squeeze(1)
            print(f"📐 Resized masks to image resolution {H}x{W}")
        masks = masks.clamp(0.0, 1.0)

        pad = max(0, int(bbox_padding))
        db = max(1, int(divisible_by))
        target_w = max(db, (int(target_width) // db) * db)
        target_h = max(db, (int(target_height) // db) * db)

        img_pad_value = self._parse_pad_color(pad_color, C, device, dtype)
        alpha_pad_value = torch.zeros(1, device=device, dtype=torch.float32)

        batch_imgs   = []
        batch_alphas = []
        bbox_meta    = []
        valid = 0
        for i in range(N):
            m_bool = masks[i] > 0.5
            if not m_bool.any():
                # Empty mask → a padded blank tile so the batch index still aligns.
                blank_img = img_pad_value.view(1, 1, C).expand(target_h, target_w, C).clone()
                blank_alpha = torch.zeros((target_h, target_w), dtype=torch.float32, device=device)
                batch_imgs.append(blank_img)
                batch_alphas.append(blank_alpha)
                bbox_meta.append({"index": i, "empty": True})
                continue

            ys, xs = torch.nonzero(m_bool, as_tuple=True)
            y0 = max(0, ys.min().item() - pad)
            x0 = max(0, xs.min().item() - pad)
            y1 = min(H, ys.max().item() + 1 + pad)
            x1 = min(W, xs.max().item() + 1 + pad)
            ch, cw = y1 - y0, x1 - x0

            crop_img = img[y0:y1, x0:x1]
            crop_alpha = masks[i][y0:y1, x0:x1]
            if apply_mask:
                crop_img = crop_img * crop_alpha.unsqueeze(-1)

            res_img = self._resize_pad(crop_img, target_h, target_w, upscale_method, img_pad_value)
            res_alpha = self._resize_pad(
                crop_alpha.unsqueeze(-1), target_h, target_w, upscale_method, alpha_pad_value
            ).squeeze(-1)

            batch_imgs.append(res_img.clamp(0.0, 1.0))
            batch_alphas.append(res_alpha.clamp(0.0, 1.0))
            bbox_meta.append({"index": i, "y0": y0, "x0": x0, "y1": y1, "x1": x1,
                              "h": ch, "w": cw, "resized_to": [target_h, target_w]})
            valid += 1

        # No masks at all → minimal valid single-tile batch.
        if not batch_imgs:
            print("ℹ️  Mask Crop & Resize: no masks — returning single padded tile.")
            blank_img = img_pad_value.view(1, 1, C).expand(target_h, target_w, C).clone().unsqueeze(0)
            blank_alpha = torch.zeros((1, target_h, target_w), dtype=torch.float32, device=device)
            return (blank_img, blank_alpha, json.dumps([]))

        cropped_batch  = torch.stack(batch_imgs,   dim=0)   # (N, target_h, target_w, C)
        cropped_alphas = torch.stack(batch_alphas, dim=0)   # (N, target_h, target_w)
        info_json = json.dumps(bbox_meta, indent=2)

        print(f"✂️  Mask Crop & Resize: {valid}/{N} non-empty | "
              f"batch {tuple(cropped_batch.shape)} | target {target_w}x{target_h} "
              f"pad='{pad_color}' method={upscale_method} apply_mask={apply_mask} padding={pad}px")
        return (cropped_batch, cropped_alphas, info_json)


NODE_CLASS_MAPPINGS = {
    "GeminiMaskResize": GeminiMaskResize,
    "GeminiMaskCrop": GeminiMaskCrop,
    "GeminiMaskCropResize": GeminiMaskCropResize,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GeminiMaskResize": "🎭 Gemini Mask Resize",
    "GeminiMaskCrop":   "🎭 Gemini Mask Crop",
    "GeminiMaskCropResize": "🎭 Gemini Mask Crop & Resize",
}

__version__ = "1.3.0"
print(f"🎭 Gemini Mask Tools v{__version__} loaded (Resize + Crop + Crop&Resize)!")
