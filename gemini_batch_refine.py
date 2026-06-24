"""
🎭 Gemini Pro Batch Refine

Iterates over a list of base images, running each through Gemini Pro with a
SHARED set of fixed reference shots. Designed to chain after Mask Crop's
images_list output for per-segment detail refinement.

Pipeline this node enables:
    Object Detection → Mask Resize → Mask Crop.images_list ─┐
                                                             ├→ Batch Refine → refined_list ─┐
                                  image_2/.../image_12 ─────┘                                 │
                                                                                              ↓
                                                           Mask Stitch ← original + alphas_list

Key differences vs Virtual Try-On Gemini Pro:
  • {image_1} is supplied per-iteration from the `images` list input. Every
    other reference (image_2..image_12) is held CONSTANT across the batch.
  • `INPUT_IS_LIST=True` lets the node receive the whole list in one call so
    iteration, progress logs, and metadata stay unified (vs ComfyUI's default
    auto-iteration which would re-init the client and lose batch context).
  • Outputs `refined_images` as a list (OUTPUT_IS_LIST=True) preserving index
    alignment with the input list — failures emit a (1,1,1,3) placeholder so
    indices still match Mask Crop's alphas_list for downstream Mask Stitch.

Version 1.0.0
"""

import os
import sys
import re
import io
import time
import base64
import hashlib
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).parent / ".env"
    if _env_path.exists():
        load_dotenv(_env_path, override=False)
    else:
        load_dotenv(override=False)
except ImportError:
    pass

try:
    from google import genai
    from google.genai import types
except ImportError as e:
    print("❌ google-genai not installed. `pip install google-genai`")
    raise

__version__ = "1.1.0"

_PLACEHOLDER_KEYS = {"your-api-key-here", "your_api_key_here", "changeme", ""}


def _hash_inputs(**kwargs) -> str:
    h = hashlib.sha1()
    for k in sorted(kwargs.keys()):
        v = kwargs[k]
        h.update(f"{k}=".encode())
        if isinstance(v, list):
            h.update(f"list[{len(v)}]".encode())
            for item in v:
                if hasattr(item, 'cpu') and hasattr(item, 'numpy'):
                    try:
                        arr = item.cpu().numpy()
                        h.update(str(arr.shape).encode())
                        h.update(arr.tobytes())
                        continue
                    except Exception:
                        pass
                h.update(repr(item).encode())
            continue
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


def _resolve_api_key(input_key: str = "") -> str:
    for candidate in (input_key, os.getenv("GOOGLE_API_KEY"), os.getenv("GEMINI_API_KEY")):
        if not candidate:
            continue
        stripped = candidate.strip()
        if stripped and stripped.lower() not in _PLACEHOLDER_KEYS:
            return stripped
    return ""


def _ensure_client(api_key_arg: str = ""):
    key = _resolve_api_key(api_key_arg)
    if not key:
        raise ValueError(
            "Gemini API Key missing. Set GOOGLE_API_KEY or GEMINI_API_KEY in the "
            "ComfyUI_Gemini/.env file (or system env)."
        )
    return genai.Client(api_key=key)


def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    if tensor is None:
        raise ValueError("Input tensor is None")
    if tensor.ndim == 4:
        tensor = tensor[0]
    arr = tensor.detach().cpu().numpy()
    if arr.max() <= 1.0:
        arr = (arr * 255.0).clip(0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def _pil_to_tensor(pil_image: Image.Image) -> torch.Tensor:
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    arr = np.array(pil_image).astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]


def _placeholder_tensor() -> torch.Tensor:
    return torch.zeros((1, 1, 1, 3), dtype=torch.float32)


def _extract_images_and_thought_signature(resp) -> Tuple[List[Image.Image], str]:
    images: List[Image.Image] = []
    thought_sig_b64 = ""

    def handle_parts(parts):
        nonlocal images, thought_sig_b64
        for part in parts:
            ts = getattr(part, "thought_signature", None)
            if ts is not None and not thought_sig_b64:
                try:
                    thought_sig_b64 = base64.b64encode(ts).decode("utf-8")
                except Exception:
                    pass
            inline = getattr(part, "inline_data", None)
            if inline is not None and getattr(inline, "data", None):
                try:
                    img = Image.open(io.BytesIO(inline.data))
                    images.append(img.convert("RGB"))
                except Exception:
                    pass

    if hasattr(resp, "parts") and resp.parts:
        handle_parts(resp.parts)
    if hasattr(resp, "candidates") and resp.candidates:
        for c in resp.candidates:
            if c.content and getattr(c.content, "parts", None):
                handle_parts(c.content.parts)
    return images, thought_sig_b64


_CUSTOM_ASPECT_LABEL = "custom"

AR_PRESET_SIZES: Dict[str, Tuple[int, int]] = {
    "1:1":   (1024, 1024),
    "2:3":   (800, 1200),
    "3:2":   (1200, 800),
    "3:4":   (900, 1200),
    "4:3":   (1200, 900),
    "4:5":   (960, 1200),
    "5:4":   (1200, 960),
    "9:16":  (675, 1200),
    "16:9":  (1200, 675),
    "21:9":  (1200, 514),
}


def _build_aspect_choices() -> List[str]:
    opts: List[str] = [_CUSTOM_ASPECT_LABEL]
    for k, (w, h) in AR_PRESET_SIZES.items():
        opts.append(f"{k} ({w}x{h})")
    return opts


_ASPECT_CHOICES = _build_aspect_choices()
_DEFAULT_ASPECT_LABEL = _CUSTOM_ASPECT_LABEL


def _parse_aspect_key(label: str) -> str:
    if label == _CUSTOM_ASPECT_LABEL:
        return _CUSTOM_ASPECT_LABEL
    return label.split()[0]


def _closest_aspect_preset(width: int, height: int) -> str:
    """Map an arbitrary width:height to the closest Gemini-supported preset key.

    Gemini's `ImageConfig.aspect_ratio` only accepts a fixed enum (1:1, 16:9, …).
    For the Custom variant of Batch Refine we let users type any width/height, then
    snap to the preset whose ratio is numerically closest. Returns the preset key
    string (e.g. "16:9") — feed it straight to `_build_smart_image_config`.
    """
    if width <= 0 or height <= 0:
        return "1:1"
    target = width / height
    best_key = "1:1"
    best_diff = abs(target - 1.0)
    for key in AR_PRESET_SIZES:
        try:
            ws, hs = key.split(":")
            ratio = float(ws) / float(hs)
        except Exception:
            continue
        diff = abs(target - ratio)
        if diff < best_diff:
            best_key = key
            best_diff = diff
    return best_key


def _build_smart_image_config(aspect_ratio: Optional[str], image_size: str):
    cfg_kwargs: Dict[str, Any] = {}
    valid_aspects = set(AR_PRESET_SIZES.keys())
    if image_size in ("1K", "2K", "4K"):
        cfg_kwargs["image_size"] = image_size
    if aspect_ratio in valid_aspects:
        cfg_kwargs["aspect_ratio"] = aspect_ratio
    if not cfg_kwargs:
        return None
    try:
        return types.ImageConfig(**cfg_kwargs)
    except Exception:
        return None


def _build_generation_config(image_config, temperature, response_modalities, extra_kwargs=None):
    kwargs: Dict[str, Any] = dict(extra_kwargs or {})
    kwargs["response_modalities"] = response_modalities
    if image_config is not None:
        kwargs["image_config"] = image_config
    if temperature is not None:
        kwargs["temperature"] = float(temperature)
    try:
        return types.GenerateContentConfig(**kwargs)
    except TypeError:
        kwargs.pop("temperature", None)
        try:
            return types.GenerateContentConfig(**kwargs)
        except TypeError:
            kwargs.pop("seed", None)
            return types.GenerateContentConfig(**kwargs)


def _flatten_image_list(images_input: List[torch.Tensor]) -> List[torch.Tensor]:
    """Flatten an INPUT_IS_LIST images input into individual (1, H, W, C) tensors.

    Handles three upstream wirings transparently:
      • OUTPUT_IS_LIST list:  [(1, H1, W1, C), (1, H2, W2, C), ...]   → kept as-is
      • Standard IMAGE batch: [(N, H, W, C)]                           → split along dim 0
      • Single image:         [(1, H, W, C)] or [(H, W, C)]            → wrapped to 4D
    """
    flat: List[torch.Tensor] = []
    for t in images_input:
        if t is None:
            continue
        if t.ndim == 4:
            for i in range(t.shape[0]):
                flat.append(t[i:i+1])
        elif t.ndim == 3:
            flat.append(t.unsqueeze(0))
        else:
            raise ValueError(f"Unexpected image tensor ndim={t.ndim}, shape={tuple(t.shape)}")
    return flat


def _first_or_none(list_input):
    """Pull the first connected entry from an INPUT_IS_LIST list input, or None."""
    if list_input is None:
        return None
    if isinstance(list_input, list):
        for v in list_input:
            if v is not None:
                return v
        return None
    return list_input


_DEFAULT_REFINEMENT_PROMPT = """Refine the details in a cropped garment image using close-up reference shots, while keeping the entire image absolutely identical to the input.

INPUTS

{image_1}: The cropped area of the garment image that needs refinement — this is the base image. The output must match this exactly in every way except the specific details being corrected
{image_2}, {image_3}, {image_4}, {image_5}: Detail reference shots — the MASTER REFERENCE for the correct logos, labels, hardware, stitching, trims, text, or any other detail that needs to be refined


TASK
Reproduce {image_1} pixel-perfectly, with one change only: replace any incorrect, blurry, hallucinated, or imprecise detail with the accurate version sourced from the reference shots.

OUTPUT RULES
Identity Lock — CRITICAL:

- The output must be the exact same image as {image_1} — same crop, same framing, same angle, same perspective, same lighting, same background, same fabric texture, same folds, same wrinkles, same shadows
- Do NOT reframe, zoom, rotate, rescale, or recompose the image in any way
- Do NOT change the image format from flat lay to 3D, from 3D to flat lay, or into any other presentation style
- Do NOT add volume, remove volume, alter the garment shape, or change any structural element
- Do NOT alter lighting, color temperature, grain, sharpness, or depth of field
- The only permitted change is the correction of specific detail content — everything else is frozen

Detail Refinement from the reference shots — CRITICAL:

- Study each detail reference at the highest possible fidelity before generating
- Every character, stroke, color, spacing, proportion, and finish in the reference must be reproduced in the refined output
- Logos: exact shape, color, typography, and layout — no simplification, no approximation, no invention
- Text: every letter must match the reference exactly — correct font weight, kerning, capitalization, and color
- Labels and tags: exact label design, stitching style, and placement as shown in the reference
- Hardware: exact shape, finish, and material appearance
- Stitching and trims: exact stitch density, color, and construction
- Treat each reference image as a forensic document — copy it, do not interpret it

Integration — CRITICAL:

- The refined detail must sit naturally within the existing image — matching the perspective, scale, lighting, and surface texture of the surrounding area in {image_1}
- The boundary between the refined area and the surrounding image must be seamless — no visible edge, no color shift, no sharpness difference, no halo
- The corrected detail must look as if it was always correct in {image_1} — not patched, not composited, not replaced


NEGATIVE RULES

- Do NOT change the image style, format, or presentation in any way
- Do NOT convert flat lay to 3D or 3D to flat lay
- Do NOT alter garment shape, volume, or structure
- Do NOT change lighting, shadows, grain, or color temperature
- Do NOT reframe, crop differently, zoom in or out, or rotate
- Do NOT invent details not present in the reference shots
- Do NOT alter any area of the image outside the detail being corrected
- Do NOT smooth, sharpen, or retouch the image beyond what is necessary for the detail correction


PRIORITY ORDER

1. Output is identical to {image_1} in every way — same crop, same style, same lighting, same structure
2. Correct detail content reproduced with forensic accuracy from the reference shots
3. Seamless integration — corrected detail matches surrounding perspective, scale, and lighting
4. Zero visible boundary between corrected area and rest of image
5. No changes outside the specific detail being corrected


OUTPUT
One image identical to {image_1} in every way — same crop, same framing, same style, same lighting — with only the incorrect detail replaced by the accurate version sourced from the reference shots, integrated seamlessly so the correction is invisible and the result reads as the original image always being correct.

The logic is simple: {image_1} is the contract for everything — format, style, lighting, structure. The reference shots are the contract for detail content only. Nothing else changes."""


class GeminiBatchRefine:
    """🎭 Gemini Pro Batch Refine — per-crop refinement against shared references."""

    INPUT_IS_LIST = True

    # `*-image-preview` variants shut down 2026-06-25. Their GA successors
    # (`gemini-3-pro-image`, `gemini-3.1-flash-image`) are offered alongside them
    # so the previews can be A/B tested before the cutover.
    IMAGE_MODELS = [
        "gemini-3-pro-image-preview",
        "gemini-3-pro-image",
        "gemini-3.1-flash-image-preview",
        "gemini-3.1-flash-image",
    ]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {
                    "tooltip": "Per-iteration {image_1} base. Wire from Mask Crop.images_list "
                               "(native-size list) or any IMAGE/IMAGE-batch source. Each entry is "
                               "refined separately against the same reference shots."
                }),
                "model": (cls.IMAGE_MODELS, {"default": "gemini-3-pro-image"}),
                "system_prompt": ("STRING", {
                    "multiline": True,
                    "dynamicPrompts": False,
                    "default": _DEFAULT_REFINEMENT_PROMPT,
                    "tooltip": "Prompt used for every iteration. {image_1} is the per-iteration base; "
                               "{image_2}..{image_12} reference the optional reference inputs."
                }),
                "aspect_ratio": (_ASPECT_CHOICES, {
                    "default": _DEFAULT_ASPECT_LABEL,
                    "tooltip": "'custom' = let the model decide based on the base image (recommended for refinement)."
                }),
                "image_size": (["1K", "2K", "4K"], {"default": "2K"}),
                "seed": ("INT", {
                    "default": 0, "min": 0, "max": 2**31 - 1,
                    "tooltip": "0 = random per iteration. Non-zero seeds yield seed+i for the i-th item, "
                               "so the same seed gives reproducible refinements across the whole batch."
                }),
                "temperature": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01
                }),
            },
            "optional": {
                "image_2": ("IMAGE",),
                "image_3": ("IMAGE",),
                "image_4": ("IMAGE",),
                "image_5": ("IMAGE",),
                "image_6": ("IMAGE",),
                "image_7": ("IMAGE",),
                "image_8": ("IMAGE",),
                "image_9": ("IMAGE",),
                "image_10": ("IMAGE",),
                "image_11": ("IMAGE",),
                "image_12": ("IMAGE",),
                "additional_prompt": ("STRING", {
                    "multiline": True, "default": "", "dynamicPrompts": False
                }),
                "project_name": ("STRING", {
                    "multiline": False, "default": "", "dynamicPrompts": False
                }),
                "stop_on_error": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "If True, abort the batch on the first failed iteration. "
                               "If False (default), insert a (1,1,1,3) placeholder and continue, "
                               "preserving index alignment with downstream alphas_list."
                }),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING", "DICT")
    RETURN_NAMES = ("refined_images", "summary", "metadata")
    OUTPUT_IS_LIST = (True, False, False)
    FUNCTION = "batch_refine"
    CATEGORY = "AI/Image Analysis/Google"
    NODE_DISPLAY_NAME = "🎭 Gemini Pro Batch Refine"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return _hash_inputs(**kwargs)

    def _build_prompt_text(self, system_prompt: str, additional_prompt: str) -> str:
        prompt_text = system_prompt or ""
        if additional_prompt and additional_prompt.strip():
            prompt_text += f"\n\nADDITIONAL CONTEXT: {additional_prompt}"
        return prompt_text

    def _resolve_aspect_for_request(self, _scalar) -> str:
        """Return the aspect key (or _CUSTOM_ASPECT_LABEL) for this iteration's request.

        Default reads the `aspect_ratio` dropdown. Subclasses can override to compute
        the aspect from any other input fields (e.g. custom width/height in the
        Custom variant) without having to duplicate the rest of `batch_refine`.
        `_scalar` is the kwargs-unwrapping closure already built by `batch_refine`.
        """
        aspect_label = _scalar("aspect_ratio", _DEFAULT_ASPECT_LABEL)
        return _parse_aspect_key(aspect_label)

    def _build_contents(self, prompt_text: str, base_pil: Image.Image,
                        ref_pils: Dict[str, Image.Image]) -> List[Any]:
        """
        Substitute placeholders inline. Same logic as VTO Pro: insert each image
        after the FIRST occurrence of its placeholder; later occurrences stay as
        text and refer back to the already-bound image. If the prompt has no
        placeholders, append all images at the end in numeric order.
        """
        all_images: Dict[str, Image.Image] = {"image_1": base_pil}
        all_images.update(ref_pils)

        referenced = set(re.findall(r'\{image_(\d+)\}', prompt_text))
        if not referenced:
            contents: List[Any] = [prompt_text]
            for key in sorted(all_images, key=lambda k: int(k.split("_")[1])):
                contents.append(all_images[key])
            return contents

        contents: List[Any] = []
        buffer = ""
        emitted = set()
        for part in re.split(r'(\{image_\d+\})', prompt_text):
            m = re.match(r'\{image_(\d+)\}', part)
            if m:
                key = f"image_{m.group(1)}"
                buffer += part
                if key not in emitted and all_images.get(key) is not None:
                    contents.append(buffer)
                    buffer = ""
                    contents.append(all_images[key])
                    emitted.add(key)
            elif part:
                buffer += part
        if buffer:
            contents.append(buffer)
        return contents

    def batch_refine(self, **kwargs):
        # INPUT_IS_LIST=True: every kwarg arrives wrapped. Unwrap scalar inputs.
        def _scalar(name, default=None):
            v = kwargs.get(name)
            if isinstance(v, list):
                return v[0] if v else default
            return v if v is not None else default

        model = _scalar("model", "gemini-3-pro-image-preview")
        system_prompt = _scalar("system_prompt", "")
        # aspect resolution is delegated to _resolve_aspect_for_request (subclass-friendly).
        image_size = _scalar("image_size", "2K")
        seed = int(_scalar("seed", 0) or 0)
        temperature = float(_scalar("temperature", 1.0) or 1.0)
        additional_prompt = _scalar("additional_prompt", "") or ""
        project_name = _scalar("project_name", "") or ""
        stop_on_error = bool(_scalar("stop_on_error", False))

        # Flatten the per-iteration base list. Accepts both list outputs and batches.
        images_list_in = kwargs.get("images") or []
        if not isinstance(images_list_in, list):
            images_list_in = [images_list_in]
        bases = _flatten_image_list(images_list_in)

        if not bases:
            raise ValueError("[Batch Refine] No images received on `images` input.")

        # Pull the constant references (one tensor per slot, take the first connected entry).
        ref_tensors: Dict[str, torch.Tensor] = {}
        for n in range(2, 13):
            key = f"image_{n}"
            t = _first_or_none(kwargs.get(key))
            if t is not None:
                ref_tensors[key] = t

        ref_pils: Dict[str, Image.Image] = {}
        for key, t in ref_tensors.items():
            try:
                ref_pils[key] = _tensor_to_pil(t)
            except Exception as e:
                print(f"[Batch Refine] Skipping {key} (decode failed): {e}")

        prompt_text = self._build_prompt_text(system_prompt, additional_prompt)

        # Subclasses (e.g. Batch Refine Custom) override _resolve_aspect_for_request
        # to compute an aspect from custom width/height instead of a preset dropdown.
        aspect_key = self._resolve_aspect_for_request(_scalar=_scalar)
        img_cfg = _build_smart_image_config(
            aspect_ratio=None if aspect_key == _CUSTOM_ASPECT_LABEL else aspect_key,
            image_size=image_size,
        )

        client = _ensure_client()

        n = len(bases)
        ref_keys_str = ", ".join(sorted(ref_pils.keys(), key=lambda k: int(k.split("_")[1]))) or "(none)"
        print(f"[Batch Refine] v{__version__} | model={model} | size={image_size} | aspect={aspect_key}")
        print(f"[Batch Refine] {n} base image(s); references: {ref_keys_str}")
        if project_name:
            print(f"[Batch Refine] project={project_name}")

        seed_is_zero = (seed == 0)
        out_tensors: List[torch.Tensor] = []
        per_item_meta: List[Dict[str, Any]] = []
        failures = 0
        t_total0 = time.time()

        for i, base_t in enumerate(bases):
            try:
                base_pil = _tensor_to_pil(base_t)
            except Exception as e:
                print(f"[Batch Refine] [{i+1}/{n}] base decode failed: {e}")
                if stop_on_error:
                    raise
                out_tensors.append(_placeholder_tensor())
                per_item_meta.append({"index": i, "error": f"base_decode: {e}"})
                failures += 1
                continue

            bw, bh = base_pil.size

            # Skip the (1,1,1,3) placeholder tiles emitted by Mask Crop for empty masks.
            if bw <= 1 and bh <= 1:
                print(f"[Batch Refine] [{i+1}/{n}] empty-tile placeholder, skipping API call.")
                out_tensors.append(_placeholder_tensor())
                per_item_meta.append({"index": i, "skipped": True, "reason": "empty_tile"})
                continue

            seed_val = (seed + i) & 0x7fffffff if not seed_is_zero else None
            extra_kwargs = {"seed": seed_val} if seed_val is not None else {}
            cfg = _build_generation_config(
                image_config=img_cfg,
                temperature=temperature,
                response_modalities=["Text", "Image"],
                extra_kwargs=extra_kwargs,
            )

            try:
                contents = self._build_contents(prompt_text, base_pil, ref_pils)
            except Exception as e:
                print(f"[Batch Refine] [{i+1}/{n}] prompt build failed: {e}")
                if stop_on_error:
                    raise
                out_tensors.append(_placeholder_tensor())
                per_item_meta.append({"index": i, "error": f"prompt_build: {e}"})
                failures += 1
                continue

            print(f"[Batch Refine] [{i+1}/{n}] base={bw}x{bh}, seed={seed_val if seed_val is not None else 'random'}")
            t0 = time.time()
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=cfg,
                )
            except Exception as e:
                print(f"[Batch Refine] [{i+1}/{n}] API error: {e}")
                if stop_on_error:
                    raise
                out_tensors.append(_placeholder_tensor())
                per_item_meta.append({"index": i, "error": f"api: {e}"})
                failures += 1
                continue
            dt = time.time() - t0

            pils, sig_b64 = _extract_images_and_thought_signature(resp)
            if not pils:
                print(f"[Batch Refine] [{i+1}/{n}] no image returned in {dt:.1f}s.")
                out_tensors.append(_placeholder_tensor())
                per_item_meta.append({"index": i, "error": "no_image_returned", "latency": dt})
                failures += 1
                continue

            refined = pils[0]
            ow, oh = refined.size
            print(f"[Batch Refine] [{i+1}/{n}] refined {ow}x{oh} in {dt:.1f}s")
            out_tensors.append(_pil_to_tensor(refined))
            per_item_meta.append({
                "index": i,
                "input_size": [bw, bh],
                "output_size": [ow, oh],
                "seed": seed_val,
                "latency": dt,
                "thought_signature": sig_b64,
            })

        total_dt = time.time() - t_total0
        ok = n - failures
        summary = (f"Batch Refine: {ok}/{n} ok, {failures} failed | model={model} "
                   f"| size={image_size} | refs={len(ref_pils)} | total={total_dt:.1f}s")
        print(f"[Batch Refine] {summary}")

        meta = {
            "version": __version__,
            "model": model,
            "image_size": image_size,
            "aspect_ratio": aspect_key,
            "n_input": n,
            "n_ok": ok,
            "n_failed": failures,
            "ref_slots": sorted(ref_pils.keys(), key=lambda k: int(k.split("_")[1])),
            "project_name": project_name,
            "total_latency": total_dt,
            "items": per_item_meta,
        }

        return (out_tensors, summary, meta)


class GeminiBatchRefineCustom(GeminiBatchRefine):
    """🎭 Gemini Pro Batch Refine Custom — same iteration/reference logic as the
    base node, but the aspect ratio is driven by user-supplied width and height
    rather than a fixed preset dropdown.

    Width/height define the *ratio*; Gemini's API only accepts a fixed enum of
    aspect strings, so the ratio is snapped to the closest supported preset
    before the call. `image_size` (1K / 2K / 4K) still controls the output
    resolution tier exactly as in the base node.
    """

    @classmethod
    def INPUT_TYPES(cls):
        base = super().INPUT_TYPES()
        # Strip the preset aspect dropdown and slot in custom_width / custom_height
        # right after image_size, keeping the rest of the input order intact.
        new_required: Dict[str, Any] = {}
        for k, v in base["required"].items():
            if k == "aspect_ratio":
                continue
            new_required[k] = v
            if k == "image_size":
                new_required["custom_width"] = ("INT", {
                    "default": 1024, "min": 64, "max": 4096, "step": 1,
                    "tooltip": "Defines the output aspect ratio together with custom_height. "
                               "Gemini snaps to the closest supported preset (1:1, 4:3, 16:9, …); "
                               "image_size still picks 1K/2K/4K for the resolution tier."
                })
                new_required["custom_height"] = ("INT", {
                    "default": 1024, "min": 64, "max": 4096, "step": 1,
                    "tooltip": "See custom_width."
                })
        return {"required": new_required, "optional": base["optional"]}

    NODE_DISPLAY_NAME = "🎭 Gemini Pro Batch Refine Custom"

    def _resolve_aspect_for_request(self, _scalar) -> str:
        w = int(_scalar("custom_width", 1024) or 1024)
        h = int(_scalar("custom_height", 1024) or 1024)
        chosen = _closest_aspect_preset(w, h)
        # Console hint so the user can see which preset their W:H snapped to.
        try:
            ws, hs = chosen.split(":")
            actual = float(ws) / float(hs)
            requested = w / h if h > 0 else actual
            print(f"[Batch Refine Custom] requested {w}x{h} (≈ {requested:.3f}) → snapped to preset {chosen} (≈ {actual:.3f})")
        except Exception:
            pass
        return chosen


NODE_CLASS_MAPPINGS = {
    "GeminiBatchRefine":       GeminiBatchRefine,
    "GeminiBatchRefineCustom": GeminiBatchRefineCustom,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GeminiBatchRefine":       "🎭 Gemini Pro Batch Refine",
    "GeminiBatchRefineCustom": "🎭 Gemini Pro Batch Refine Custom",
}
