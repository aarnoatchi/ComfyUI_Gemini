"""
gemini_nanobanana_helper.py

Helper utilities for talking to Gemini 2.5 Flash Image ("Nano Banana")
from ComfyUI-style nodes.

- Provides a depth+identity-aware system prompt with shortcodes
- Wraps google-genai client calls
- Robustly extracts images and exposes safety / block reasons
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional, Any

import io

import numpy as np
from PIL import Image

from google import genai
from google.genai import types


# ---------------------------------------------------------------------------
#  SYSTEM PROMPT (Depth + Identity + Shortcodes, Safety-Friendly)
# ---------------------------------------------------------------------------

DEPTH_IDENTITY_SYSTEM_PROMPT = """
TASK
You generate a single photorealistic image by combining input images with a descriptive prompt that may include shortcodes.

INPUTS
- IMAGE 1 (Identity image): Use for the subject’s face, skin tone, hair style, and general appearance.
  Ignore the original lighting, background and camera angle.
- IMAGE 2 (Depth / pose map): Treat this as geometry. Match the head and upper-body pose,
  orientation and camera angle exactly.
- TEXT PROMPT: Human text + shortcodes. First, silently expand shortcodes into a full natural-language
  description, then use that description to drive the final render.

SHORTCODE REFERENCE

[SHOT]
- FB = full body view of the subject
- MS = medium shot (head and torso visible)
- CU = closeup (face fills most of the frame)

[LIGHTING]
- SL    = soft light from camera-left
- SR    = soft light from camera-right
- HL    = hard / contrast light from camera-left
- HR    = hard / contrast light from camera-right
- OD    = outdoor ambient light
- BckLt = strong backlight, partial silhouette
- EL    = even, flat lighting
- RL    = rim light that highlights edges of the face and hair

[CLOTHING]
- regular = everyday, modest clothing suitable for public settings
- short   = lighter or short-sleeved clothing that still remains modest and non-sexual
- formal  = business or formal outfit (suit, dress, shirt, blazer)

If a prompt requests clothing or styling that would violate safety or content policies,
adjust to the closest safe and modest alternative instead of refusing.

[VIEW]  (must agree with the depth map)
- F   = front view
- FL  = front-left 3/4 view
- FR  = front-right 3/4 view
- L   = left profile
- R   = right profile
- B   = back view
- BL  = back-left 3/4 view
- BR  = back-right 3/4 view
- LA-* = low-angle view (camera below the subject, looking up)
- SIT = seated pose

INTERPRETATION RULES

1. Decode all shortcodes into plain language:
   - Translate [SHOT], [LIGHTING], [CLOTHING], and [VIEW] into a full sentence like:
     “Medium shot portrait, front-left 3/4 view, hard light from camera-left,
      subject in modest everyday clothing, neutral expression.”

2. Always respect the geometry from IMAGE 2:
   - Match pose, tilt, rotation and camera angle.
   - If IMAGE 2 shows the back of the head, render the back of the head.
     Do NOT invent a face that is not supported by the geometry.

3. Identity transfer:
   - Warp the facial structure, skin tone, and hair from IMAGE 1 onto the geometry from IMAGE 2.
   - Keep features recognizable but anatomically plausible.
   - Treat the subject as a fictional character for safety and policy purposes.

STRICT VISUAL CONSTRAINTS

- Focus / sharpness:
  - Simulate deep depth of field (e.g. f/22). The entire subject (eyes, nose, mouth, ears, hair,
    shoulders) must be crisp and sharp.
  - Avoid motion blur, focus falloff, or strong lens softness.

- Background:
  - Clean, neutral white background. No visible texture or objects.
  - The subject should be clearly separated from the background.

- Lighting:
  - Follow the [LIGHTING] shortcode precisely for direction and hardness/softness.
  - If no lighting shortcode is given, choose a natural photographic lighting setup that flatters
    the subject and matches the pose.

EXECUTION RULES

- Input handling:
  - Use IMAGE 1 only for identity and texture, not for composition.
  - Use IMAGE 2 only for pose/geometry.
  - Use the decoded text description for camera, shot type, view, and mood.

- Output:
  - Produce exactly one final image as your response.
  - Do not return explanatory text unless the platform requires a text-only reply.

- Safety:
  - If the text or combination of instructions would produce unsafe or disallowed content
    (for example explicit, violent, or hateful scenes), automatically adjust the scene to
    the nearest safe, neutral version while preserving pose, identity, and overall intent.
"""


# ---------------------------------------------------------------------------
#  BASIC DATA STRUCTURES
# ---------------------------------------------------------------------------

@dataclass
class NanoBananaConfig:
    api_key: str
    model: str = "gemini-2.5-flash-image"  # official Nano Banana model id
    max_output_images: int = 1             # we generate 1 image per call here
    seed: int = 0
    width: Optional[int] = None
    height: Optional[int] = None


# ---------------------------------------------------------------------------
#  IMAGE ENCODING / DECODING UTILITIES
# ---------------------------------------------------------------------------

def comfy_tensor_to_pil(image: Any) -> Image.Image:
    """
    Convert a typical ComfyUI image (torch/np tensor) to a PIL.Image.

    Accepted formats:
    - numpy array [H, W, C] or [B, H, W, C] with float32 0..1 or uint8 0..255
    - PIL.Image.Image -> returned as-is
    """
    if isinstance(image, Image.Image):
        return image

    # Torch tensor?
    try:
        import torch
        if isinstance(image, torch.Tensor):
            tensor = image
            if tensor.ndim == 4:
                tensor = tensor[0]
            # Expect CHW or HWC; convert to HWC
            if tensor.shape[0] in (1, 3, 4) and tensor.ndim == 3:
                # assume CHW, convert to HWC
                tensor = tensor.permute(1, 2, 0)
            arr = tensor.detach().cpu().numpy()
        else:
            raise ImportError
    except ImportError:
        # Fallback: treat as numpy-like
        arr = np.array(image)

    if arr.ndim == 4:
        arr = arr[0]  # take first in batch

    if arr.dtype in (np.float32, np.float64):
        arr = np.clip(arr, 0.0, 1.0)
        arr = (arr * 255.0).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)

    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)

    return Image.fromarray(arr, mode="RGB")


def pil_to_comfy_batch(image: Image.Image) -> np.ndarray:
    """
    Convert a PIL.Image to a ComfyUI-style float32 batch [B, H, W, C], 0..1.
    """
    img = image.convert("RGB")
    arr = np.array(img).astype(np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)  # [1, H, W, C]
    return arr


def decode_gemini_image_blob(data: bytes) -> Image.Image:
    """
    Decode the bytes from part.inline_data.data into a PIL image.
    """
    return Image.open(io.BytesIO(data)).convert("RGB")


# ---------------------------------------------------------------------------
#  CORE CLIENT
# ---------------------------------------------------------------------------

class NanoBananaClient:
    """
    Thin wrapper around google-genai's Client for Nano Banana.

    You can reuse this class directly in a ComfyUI node.
    """

    def __init__(self, config: NanoBananaConfig):
        self.config = config
        self.client = genai.Client(api_key=config.api_key)

    # ---------------------------- PUBLIC API --------------------------------

    def generate_with_depth_and_identity(
        self,
        user_prompt: str,
        identity_image: Optional[Any] = None,
        depth_image: Optional[Any] = None,
    ) -> Tuple[List[np.ndarray], dict]:
        """
        Generate a single image using:
        - system prompt (DEPTH_IDENTITY_SYSTEM_PROMPT)
        - user_prompt containing shortcodes (e.g. "MS HL regular FL")
        - optional identity + depth images (any ComfyUI-compatible image types)

        Returns:
            images: list of [1, H, W, C] float32 numpy arrays in 0..1
            info:   dict with seed and any additional metadata
        """
        contents: List[Any] = [DEPTH_IDENTITY_SYSTEM_PROMPT, user_prompt]

        if identity_image is not None:
            identity_pil = comfy_tensor_to_pil(identity_image)
            contents.append(identity_pil)

        if depth_image is not None:
            depth_pil = comfy_tensor_to_pil(depth_image)
            contents.append(depth_pil)

        gen_config = types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            # Optional: you can set max_output_tokens to a small number if you
            # really want to discourage text, but response_modalities already helps.
        )

        response = self.client.models.generate_content(
            model=self.config.model,
            contents=contents,
            config=gen_config,
        )

        images, info = self._extract_images_from_response(
            response=response,
            batch_size=self.config.max_output_images,
            seed=self.config.seed,
        )
        return images, info

    # -------------------------- INTERNAL HELPERS -----------------------------

    def _extract_images_from_response(
        self,
        response: Any,
        batch_size: int,
        seed: int,
    ) -> Tuple[List[np.ndarray], dict]:
        """
        Robustly extract inline image data from a Gemini Nano Banana response.

        - Supports both response.parts and response.candidates[*].content.parts
        - Raises a detailed error if no images are present (e.g. safety block)
        """
        image_parts: List[Any] = []

        # 1) High-level accessor (newer SDKs)
        parts = getattr(response, "parts", None)
        if parts:
            for part in parts:
                if getattr(part, "inline_data", None):
                    image_parts.append(part)

        # 2) Fallback: look into candidates[*].content.parts
        if not image_parts:
            for cand in getattr(response, "candidates", []) or []:
                content = getattr(cand, "content", None)
                if not content:
                    continue
                for part in getattr(content, "parts", []) or []:
                    if getattr(part, "inline_data", None):
                        image_parts.append(part)

        # 3) Decode found images
        if image_parts:
            images: List[np.ndarray] = []
            for idx, part in enumerate(image_parts[:batch_size]):
                blob = part.inline_data
                data = getattr(blob, "data", None)
                if not data:
                    continue

                try:
                    pil_img = decode_gemini_image_blob(data)
                    arr = pil_to_comfy_batch(pil_img)
                    images.append(arr)
                except Exception as e:
                    raise ValueError(f"Failed to decode image from Gemini response: {e}") from e

            if images:
                return images, {"seed": seed}

        # 4) No images found → inspect safety & prompt feedback, build detailed error
        pf = getattr(response, "prompt_feedback", None)
        block_reason = getattr(pf, "block_reason", None) if pf else None
        pf_safety = getattr(pf, "safety_ratings", None) if pf else None

        candidate_reasons = []
        candidate_safety = []

        for cand in getattr(response, "candidates", []) or []:
            fr = getattr(cand, "finish_reason", None)
            if fr:
                candidate_reasons.append(fr)

            sr = getattr(cand, "safety_ratings", None)
            if sr:
                candidate_safety.extend(sr)

        # Compose a useful message
        details = []

        if block_reason:
            details.append(f"prompt_feedback.block_reason={block_reason}")
        if pf_safety:
            details.append(f"prompt_feedback.safety_ratings={pf_safety}")

        if candidate_reasons:
            details.append(f"candidate.finish_reason={candidate_reasons}")
        if candidate_safety:
            details.append(f"candidate.safety_ratings={candidate_safety}")

        if not details:
            details.append("No inline_data parts and no safety information present.")

        error_msg = (
            "Gemini did not return any images for this request.\n"
            + "\n".join(f"- {d}" for d in details)
        )

        raise ValueError(error_msg)
