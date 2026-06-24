"""
🎭 Gemini Mask Stitch
Composite a refined image back onto an original at a mask-defined location.

Built to be:
  • mask-driven (no InpaintCrop "stitcher" object required)
  • two-layer (top cutout + bottom original returned separately so the merge
    can be tuned downstream non-destructively)
  • seam-aware (pre-shrink + feather + optional Reinhard color match)
  • fast (pure torch on the input device, no PIL round-trips)

Version 1.0.0
"""

import torch
import torch.nn.functional as F
import traceback


class GeminiMaskStitch:
    FIT_MODES = ["cover", "contain", "stretch"]

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "original_image": ("IMAGE", {
                    "tooltip": "Full-resolution base image — becomes the bottom layer."
                }),
                "refined_image": ("IMAGE", {
                    "tooltip": "Inpainted / upscaled / edited region. Sized to the mask bbox according to fit_mode."
                }),
                "mask": ("MASK", {
                    "tooltip": "Where to place the refined image. Batched masks collapse via amax to a single union alpha."
                }),
            },
            "optional": {
                "fit_mode": (s.FIT_MODES, {
                    "default": "cover",
                    "tooltip": (
                        "How to fit refined into the mask bbox when aspect ratios differ:\n"
                        "  cover   — preserve aspect, scale to fill bbox, crop overflow (best for Nano Banana inpaint)\n"
                        "  contain — preserve aspect, scale to fit inside bbox, gaps reveal the bottom layer\n"
                        "  stretch — fill bbox exactly, distorts aspect (legacy behaviour)"
                    )
                }),
                "feather_pixels": ("INT", {
                    "default": 8, "min": 0, "max": 256, "step": 1,
                    "tooltip": "Soft alpha edge in pixels. Higher = smoother seam."
                }),
                "pre_shrink_alpha": ("INT", {
                    "default": 2, "min": 0, "max": 32, "step": 1,
                    "tooltip": "Erode alpha by N px before feathering — kills the 1-px halo of original colour that bleeds at the boundary."
                }),
                "match_color": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Reinhard mean/std transfer from the underlying original region to the refined image. Reduces 'this patch looks brighter' seams."
                }),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("composited", "top_layer", "bottom_layer", "alpha")
    FUNCTION = "stitch"
    OUTPUT_NODE = False
    CATEGORY = "AI/Image Analysis/Google"
    NODE_DISPLAY_NAME = "🎭 Gemini Mask Stitch"

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _resize_to(img_hwc: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
        """Bilinear resize (H, W, C) -> (target_h, target_w, C)."""
        chw = img_hwc.permute(2, 0, 1).unsqueeze(0).float()
        out = F.interpolate(chw, size=(target_h, target_w), mode='bilinear', align_corners=False)
        return out.squeeze(0).permute(1, 2, 0)

    @staticmethod
    def _compute_fit(ref_h: int, ref_w: int, bbox_h: int, bbox_w: int, mode: str):
        """Geometry for placing a refined image into a bbox under one of three fit modes.

        Returns: (resize_h, resize_w, crop_y0, crop_x0, crop_h, crop_w, place_y0, place_x0)
          • resize_*  — what to resize the source refined image to
          • crop_*    — which slice of the resized refined to actually use
          • place_*   — offset within the bbox where that slice is placed

        Aspect-preserving modes (`cover`, `contain`) ensure refined content keeps its
        original proportions; only `stretch` distorts.
        """
        if mode == "stretch" or ref_h == 0 or ref_w == 0:
            return bbox_h, bbox_w, 0, 0, bbox_h, bbox_w, 0, 0

        ref_aspect = ref_w / ref_h
        bbox_aspect = bbox_w / bbox_h if bbox_h > 0 else ref_aspect

        if mode == "contain":
            # Scale refined to fit INSIDE the bbox, then centre — gaps reveal bottom layer.
            if ref_aspect > bbox_aspect:
                resize_w = bbox_w
                resize_h = max(1, int(round(bbox_w / ref_aspect)))
            else:
                resize_h = bbox_h
                resize_w = max(1, int(round(bbox_h * ref_aspect)))
            place_y0 = (bbox_h - resize_h) // 2
            place_x0 = (bbox_w - resize_w) // 2
            return resize_h, resize_w, 0, 0, resize_h, resize_w, place_y0, place_x0

        # mode == "cover": scale refined to COVER the bbox, then centre-crop the overflow.
        if ref_aspect > bbox_aspect:
            resize_h = bbox_h
            resize_w = max(bbox_w, int(round(bbox_h * ref_aspect)))
        else:
            resize_w = bbox_w
            resize_h = max(bbox_h, int(round(bbox_w / ref_aspect)))
        crop_y0 = max(0, (resize_h - bbox_h) // 2)
        crop_x0 = max(0, (resize_w - bbox_w) // 2)
        return resize_h, resize_w, crop_y0, crop_x0, bbox_h, bbox_w, 0, 0

    @staticmethod
    def _erode(alpha_2d: torch.Tensor, radius: int) -> torch.Tensor:
        """Morphological erosion via -max_pool(-alpha). Works on soft alphas too."""
        if radius <= 0:
            return alpha_2d
        k = 2 * radius + 1
        neg = -alpha_2d.unsqueeze(0).unsqueeze(0)
        eroded = -F.max_pool2d(neg, kernel_size=k, stride=1, padding=radius)
        return eroded.squeeze(0).squeeze(0).clamp(0.0, 1.0)

    @staticmethod
    def _gaussian_blur_2d(alpha_2d: torch.Tensor, radius: int) -> torch.Tensor:
        """Separable Gaussian blur via two 1D conv2d passes — much faster than 2D."""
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
    def _reinhard_transfer(refined_hwc: torch.Tensor,
                           original_in_region: torch.Tensor,
                           refined_in_region: torch.Tensor) -> torch.Tensor:
        """Mean/std colour transfer from original-region statistics onto refined."""
        eps = 1e-6
        src_mean = refined_in_region.mean(dim=0)
        src_std  = refined_in_region.std(dim=0).clamp_min(eps)
        tgt_mean = original_in_region.mean(dim=0)
        tgt_std  = original_in_region.std(dim=0).clamp_min(eps)
        return ((refined_hwc - src_mean) * (tgt_std / src_std) + tgt_mean).clamp(0.0, 1.0)

    # ------------------------------------------------------------------- main

    def stitch(self, original_image, refined_image, mask,
               fit_mode="cover", feather_pixels=8, pre_shrink_alpha=2, match_color=False):
        try:
            # ComfyUI IMAGE = (B, H, W, C) float32. Take batch[0] for compositing;
            # the multi-batch case (per-detection composites) is reserved for v2.
            orig = original_image[0] if original_image.ndim == 4 else original_image
            ref  = refined_image[0]  if refined_image.ndim  == 4 else refined_image

            H, W, _ = orig.shape
            device = orig.device

            # Collapse mask batch via amax → single (H, W) union alpha.
            if mask.ndim == 3:
                alpha = mask.amax(dim=0)
            else:
                alpha = mask
            alpha = alpha.to(device).float()

            # Mask might come in at a different resolution; resize to image size.
            if alpha.shape != (H, W):
                alpha = F.interpolate(
                    alpha.unsqueeze(0).unsqueeze(0),
                    size=(H, W), mode='bilinear', align_corners=False
                ).squeeze(0).squeeze(0)
            alpha = alpha.clamp(0.0, 1.0)

            # Find tight bbox of the masked region (anything > 0.5).
            mask_bool = alpha > 0.5
            if not mask_bool.any():
                print("ℹ️  Mask Stitch: empty mask — returning original unchanged.")
                empty_top   = torch.zeros_like(original_image)
                empty_alpha = torch.zeros((1, H, W), dtype=torch.float32, device=device)
                return (original_image, empty_top, original_image, empty_alpha)

            ys, xs = torch.nonzero(mask_bool, as_tuple=True)
            y0, y1 = ys.min().item(), ys.max().item() + 1
            x0, x1 = xs.min().item(), xs.max().item() + 1
            bbox_h, bbox_w = y1 - y0, x1 - x0
            ref_h, ref_w = ref.shape[0], ref.shape[1]

            # 1. Compute fit geometry: resize → optional crop → place at offset within bbox.
            (rsz_h, rsz_w,
             crop_y, crop_x, crop_h, crop_w,
             place_y, place_x) = self._compute_fit(ref_h, ref_w, bbox_h, bbox_w, fit_mode)

            ref_resized = self._resize_to(ref.to(device), rsz_h, rsz_w)
            ref_placed  = ref_resized[crop_y:crop_y + crop_h, crop_x:crop_x + crop_w]

            # Absolute placement coords on the full canvas.
            abs_y0 = y0 + place_y
            abs_x0 = x0 + place_x
            abs_y1 = abs_y0 + crop_h
            abs_x1 = abs_x0 + crop_w
            print(f"🎭 Mask Stitch: bbox=({x0},{y0})-({x1},{y1}) → {bbox_w}x{bbox_h}; "
                  f"refined {ref_w}x{ref_h} → {fit_mode} → "
                  f"placed {crop_w}x{crop_h} at ({abs_x0},{abs_y0})")

            # 2. Optional Reinhard colour match — sample stats from the bottom under the
            # silhouette, transfer to the placed refined slice. We restrict the sampling
            # window to the actually-placed rectangle so contain mode doesn't include gaps.
            if match_color:
                placement_mask_bool = mask_bool[abs_y0:abs_y1, abs_x0:abs_x1]
                if placement_mask_bool.any():
                    orig_region = orig[abs_y0:abs_y1, abs_x0:abs_x1][placement_mask_bool]
                    ref_region  = ref_placed[placement_mask_bool]
                    ref_placed  = self._reinhard_transfer(ref_placed, orig_region, ref_region)
                    print("   🎨 Color match applied (Reinhard mean/std)")

            # 3. Build top_layer for OUTPUT: black canvas with the placed refined.
            top_layer = torch.zeros_like(orig)
            top_layer[abs_y0:abs_y1, abs_x0:abs_x1] = ref_placed

            # 4. Process alpha: erode (kill halo) → feather (kill seam).
            alpha_proc = self._erode(alpha, int(pre_shrink_alpha))
            alpha_proc = self._gaussian_blur_2d(alpha_proc, int(feather_pixels))

            # 5. Composite buffer = `original` outside the refined placement, refined inside.
            # This kills two artifacts at once:
            #   a) the black-halo bug when alpha feather extends past the placement
            #   b) the contain-mode gap-darken (gaps fall back to bottom, not black)
            top_for_composite = orig.clone()
            top_for_composite[abs_y0:abs_y1, abs_x0:abs_x1] = ref_placed

            alpha_3 = alpha_proc.unsqueeze(-1)  # (H, W, 1) broadcasts over (H, W, C)
            composited = (orig * (1.0 - alpha_3) + top_for_composite * alpha_3).clamp(0.0, 1.0)

            # ComfyUI conventions: IMAGE is (B, H, W, C), MASK is (B, H, W).
            composited_out = composited.unsqueeze(0)
            top_out        = top_layer.unsqueeze(0)
            bottom_out     = original_image  # passes through unmodified
            alpha_out      = alpha_proc.unsqueeze(0)

            print(f"✅ Mask Stitch complete: out={tuple(composited_out.shape)}, "
                  f"alpha range=[{alpha_proc.min().item():.2f},{alpha_proc.max().item():.2f}]")
            return (composited_out, top_out, bottom_out, alpha_out)

        except Exception as e:
            print(f"❌ Mask Stitch error: {e}")
            print(traceback.format_exc())
            # Safe fallback: pass-through original on every output.
            H = original_image.shape[1]
            W = original_image.shape[2]
            empty_alpha = torch.zeros((1, H, W), dtype=torch.float32)
            empty_top   = torch.zeros_like(original_image)
            return (original_image, empty_top, original_image, empty_alpha)


NODE_CLASS_MAPPINGS = {
    "GeminiMaskStitch": GeminiMaskStitch
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GeminiMaskStitch": "🎭 Gemini Mask Stitch"
}

__version__ = "1.1.0"
print(f"🎭 Gemini Mask Stitch Node v{__version__} loaded!")
