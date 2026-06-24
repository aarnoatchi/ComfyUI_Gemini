"""
ComfyUI Node for Google Gemini Object Detection
Detect and localize objects using Gemini 2.0+ spatial understanding
Version 1.0.0
"""

import os
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import json
import traceback
import re

# Load the .env that ships next to this node so the resolver finds GOOGLE_API_KEY
# even if this module is imported before __init__.py runs.
try:
    from dotenv import load_dotenv
    from pathlib import Path as _Path
    _env_path = _Path(__file__).parent / ".env"
    if _env_path.exists():
        load_dotenv(_env_path, override=False)
except ImportError:
    pass

try:
    from google import genai
    from google.genai import types
    print("✅ Google Gen AI library loaded for Object Detection")
except ImportError as e:
    print("❌ google-genai package required. Install: pip install google-genai")
    raise


_PLACEHOLDER_KEYS = {"your-api-key-here", "your_api_key_here", "changeme", ""}


def _hash_inputs(**kwargs) -> str:
    """Stable content-based hash of all node inputs for IS_CHANGED.
    Same image bytes + same seed + same params → same hash → ComfyUI cache hit (no API call)."""
    import hashlib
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


def _resolve_api_key(input_key: str) -> str:
    """Resolve an API key from (in order) the node input, GOOGLE_API_KEY, GEMINI_API_KEY.
    Placeholder template values from the shipped .env are treated as unset."""
    for candidate in (input_key, os.getenv("GOOGLE_API_KEY"), os.getenv("GEMINI_API_KEY")):
        if not candidate:
            continue
        stripped = candidate.strip()
        if stripped and stripped.lower() not in _PLACEHOLDER_KEYS:
            return stripped
    return ""


class GeminiObjectDetection:
    """
    ComfyUI node for object detection using Google's Gemini models
    Detects objects and returns bounding boxes with labels
    """
    
    # Models with enhanced object detection.
    # Gemini 3.x delivers the best spatial reasoning for bounding boxes as of 2026-04.
    # `gemini-3-pro-preview` was retired 2026-03-26 — use `gemini-3.1-pro-preview`.
    # `*-image-preview` variants are primarily for image generation, but they retain
    # the underlying multimodal vision capabilities and can return JSON detections too.
    # `gemini-3-pro-image-preview` shuts down 2026-06-25; its GA successor
    # `gemini-3-pro-image` is offered alongside it for testing before the cutover.
    # 3.5 Flash + 3.1 Flash Lite/Image added 2026-06-08 for full 3.x coverage.
    # (Google's deprecations page lists no `gemini-3.5-pro` or plain GA
    # `gemini-3.1-flash`, so those phantom IDs are intentionally omitted.)
    DETECTION_MODELS = [
        "gemini-3.5-flash",
        "gemini-3.1-pro-preview",
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-image",
        "gemini-3-pro-image-preview",
        "gemini-3-pro-image",
        "gemini-3-flash-preview",
        "gemini-2.5-pro",
        "gemini-2.5-flash",
    ]
    
    # Output formats
    OUTPUT_MODES = ["annotated_image", "json_only", "both"]
    
    # Annotation styles
    ANNOTATION_STYLES = ["boxes", "boxes_labels", "labels_only"]
    
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "Input image for object detection"
                }),
                "model": (s.DETECTION_MODELS, {
                    "default": "gemini-3.1-pro-preview",
                    "tooltip": "Gemini model for detection. 3.1 Pro gives the strongest spatial accuracy; 3 Flash is faster; 2.5 models are the stable fallback."
                }),
                "detection_prompt": ("STRING", {
                    "multiline": True,
                    "default": "Detect all objects in this image.",
                    "tooltip": "Describe what objects to detect (e.g., 'Detect all people and vehicles')"
                }),
                "output_mode": (s.OUTPUT_MODES, {
                    "default": "both",
                    "tooltip": "Output format: annotated image, JSON data, or both"
                }),
                "annotation_style": (s.ANNOTATION_STYLES, {
                    "default": "boxes_labels",
                    "tooltip": "How to draw annotations"
                }),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 0x7fffffff,  # Gemini's generation_config.seed is INT32; UINT64 overflows it.
                    "control_after_generate": True,
                    "tooltip": "Same seed + same image + same params → cached (no API call). "
                               "Set 'control after generate' to 'fixed' to keep the result; "
                               "'increment'/'randomize' to re-run on each queue."
                }),
            },
            "optional": {
                "use_descriptive_labels": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Use descriptive labels instead of generic ones"
                }),
                "confidence_threshold": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "Minimum confidence for detections (0 = all detections)"
                }),
                "box_thickness": ("INT", {
                    "default": 3,
                    "min": 1,
                    "max": 20,
                    "tooltip": "Thickness of bounding box lines"
                }),
                "font_size": ("INT", {
                    "default": 20,
                    "min": 10,
                    "max": 100,
                    "tooltip": "Font size for labels"
                }),
                "box_color": ("STRING", {
                    "default": "#00FF00",
                    "tooltip": "Hex color for bounding boxes (e.g., #00FF00 for green)"
                }),
                "temperature": ("FLOAT", {
                    "default": 0.2,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.1,
                    "tooltip": "Lower = more consistent, Higher = more creative"
                }),
            }
        }
    
    RETURN_TYPES = ("IMAGE", "MASK", "MASK", "STRING", "STRING")
    RETURN_NAMES = ("annotated_image", "masks", "union_mask", "detections_json", "summary")
    FUNCTION = "detect_objects"
    OUTPUT_NODE = False
    CATEGORY = "AI/Image Analysis/Google"
    NODE_DISPLAY_NAME = "🔍 Gemini Object Detection"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        """Cache key — re-run only if image, seed, or any param actually changed."""
        return _hash_inputs(**kwargs)
    
    def __init__(self):
        self.client = None
        self.last_api_key = None
        print("🔍 Gemini Object Detection Node initialized")
    
    def _initialize_client(self):
        """Initialize Gemini client from .env / environment vars."""
        resolved = _resolve_api_key("")
        if not resolved:
            raise ValueError(
                "No Google API key found. Set GOOGLE_API_KEY (or GEMINI_API_KEY) "
                "in the .env file next to this node, or export it in your shell."
            )

        if resolved != self.last_api_key:
            self.client = genai.Client(api_key=resolved)
            self.last_api_key = resolved
            print("✅ Gemini client initialized for object detection")
    
    def _tensor_to_pil(self, tensor: torch.Tensor) -> Image.Image:
        """Convert ComfyUI tensor to PIL Image"""
        if len(tensor.shape) == 4:
            tensor = tensor[0]
        
        i = 255. * tensor.cpu().numpy()
        img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))
        
        if img.mode not in ['RGB', 'RGBA']:
            img = img.convert('RGB')
        
        return img
    
    def _pil_to_tensor(self, pil_image: Image.Image) -> torch.Tensor:
        """Convert PIL Image to ComfyUI tensor"""
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        
        numpy_image = np.array(pil_image).astype(np.float32) / 255.0
        tensor = torch.from_numpy(numpy_image).unsqueeze(0)
        
        return tensor
    
    def _parse_json_response(self, text: str) -> dict:
        """Extract JSON from response text"""
        # Remove markdown code blocks
        text = re.sub(r'```json\s*', '', text)
        text = re.sub(r'```\s*', '', text)
        text = text.strip()
        
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to find JSON array in text
            match = re.search(r'\[.*\]', text, re.DOTALL)
            if match:
                return json.loads(match.group())
            raise ValueError("Could not parse JSON from response")
    
    def _hex_to_rgb(self, hex_color: str) -> tuple:
        """Convert hex color to RGB tuple"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    
    def _draw_detections(self, image: Image.Image, detections: list, 
                        annotation_style: str, box_thickness: int, 
                        font_size: int, box_color: str) -> Image.Image:
        """Draw bounding boxes and labels on image"""
        img_draw = image.copy()
        draw = ImageDraw.Draw(img_draw)
        
        # Load font
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
        except:
            font = ImageFont.load_default()
        
        # Convert color
        color = self._hex_to_rgb(box_color)
        
        width, height = image.size
        
        for detection in detections:
            # Get bounding box (normalized 0-1000)
            box = detection.get('box_2d', [])
            if len(box) != 4:
                continue
            
            # Convert to pixel coordinates
            y0 = int(box[0] / 1000 * height)
            x0 = int(box[1] / 1000 * width)
            y1 = int(box[2] / 1000 * height)
            x1 = int(box[3] / 1000 * width)
            
            # Validate coordinates
            if y0 >= y1 or x0 >= x1:
                continue
            
            label = detection.get('label', 'object')
            
            # Draw based on style
            if annotation_style in ["boxes", "boxes_labels"]:
                # Draw bounding box
                draw.rectangle([x0, y0, x1, y1], outline=color, width=box_thickness)
            
            if annotation_style in ["boxes_labels", "labels_only"]:
                # Draw label background
                bbox = draw.textbbox((x0, y0 - font_size - 5), label, font=font)
                draw.rectangle(bbox, fill=color)
                
                # Draw label text
                draw.text((x0, y0 - font_size - 5), label, fill=(0, 0, 0), font=font)

        return img_draw

    def _create_box_masks(self, size: tuple, detections: list) -> torch.Tensor:
        """Build per-detection rectangular masks for ComfyUI.

        Args:
            size: (width, height) of the *original* image the masks must align with.
            detections: list of dicts with ``box_2d`` in 0-1000 normalized coords.

        Returns:
            Tensor of shape (B, H, W), float32, values in {0.0, 1.0} — one mask per
            valid detection. Falls back to a single zero mask if no boxes survive.
        """
        width, height = size
        masks = []
        for det in detections:
            box = det.get('box_2d', [])
            if len(box) != 4:
                continue

            # box_2d is [y0, x0, y1, x1] on a 0-1000 grid — independent of API-side resize.
            y0 = max(0, min(height, int(box[0] / 1000 * height)))
            x0 = max(0, min(width,  int(box[1] / 1000 * width)))
            y1 = max(0, min(height, int(box[2] / 1000 * height)))
            x1 = max(0, min(width,  int(box[3] / 1000 * width)))

            if y0 >= y1 or x0 >= x1:
                continue

            m = np.zeros((height, width), dtype=np.float32)
            m[y0:y1, x0:x1] = 1.0
            masks.append(m)

        if not masks:
            return torch.zeros((1, height, width), dtype=torch.float32)
        return torch.from_numpy(np.stack(masks, axis=0))

    def detect_objects(self, image, model, detection_prompt, output_mode,
                      annotation_style, seed=0, use_descriptive_labels=True,
                      confidence_threshold=0.0, box_thickness=3, font_size=20,
                      box_color="#00FF00", temperature=0.2):
        """
        Detect objects in image using Gemini
        """
        print(f"🔍 Starting Gemini Object Detection")
        
        try:
            # Initialize client
            self._initialize_client()
            
            # Keep the original full-res image for annotation + masks.
            # Only resize a *copy* for the API call when above 4K (max dim > 3840),
            # since Gemini doesn't gain accuracy past ~2048 and oversized payloads slow it down.
            pil_full = self._tensor_to_pil(image)
            orig_width, orig_height = pil_full.size
            print(f"📸 Image size: {orig_width}x{orig_height}")

            API_RESIZE_TRIGGER = 3840  # one of the dims must exceed this to resize
            API_TARGET_MAX = 2048      # downsized image's longest side
            if max(orig_width, orig_height) > API_RESIZE_TRIGGER:
                ratio = API_TARGET_MAX / max(orig_width, orig_height)
                api_w = int(orig_width * ratio)
                api_h = int(orig_height * ratio)
                pil_for_api = pil_full.resize((api_w, api_h), Image.Resampling.LANCZOS)
                print(f"📐 Resized for API: {api_w}x{api_h} (input was above 4K)")
            else:
                pil_for_api = pil_full
            
            # Build detection prompt
            full_prompt = f"""{detection_prompt}
Output a JSON list of bounding boxes where each entry contains:
- "box_2d": bounding box in format [y0, x0, y1, x1] with normalized coordinates (0-1000)
- "label": {'descriptive text label' if use_descriptive_labels else 'object class name'}

Return ONLY the JSON array, no additional text."""
            
            # Configure generation. Gemini's `generation_config.seed` is TYPE_INT32 on
            # the wire — values above 2^31-1 produce a 400 INVALID_ARGUMENT. Mask the
            # input down to that range; also fall back if an older SDK has no seed=.
            api_seed = int(seed) & 0x7fffffff
            config_kwargs = {
                "temperature": temperature,
                "response_modalities": ["TEXT"],
            }
            try:
                generation_config = types.GenerateContentConfig(seed=api_seed, **config_kwargs)
            except (TypeError, ValueError) as cfg_err:
                print(f"ℹ️  SDK does not accept seed= on GenerateContentConfig ({cfg_err}); "
                      f"continuing without it. Local IS_CHANGED cache still uses the seed.")
                generation_config = types.GenerateContentConfig(**config_kwargs)
            
            # Make API call (uses the resized copy when applicable; box_2d coords
            # come back in 0-1000 normalized space so they project cleanly back onto pil_full)
            print(f"🎯 Detecting objects with {model}...")
            response = self.client.models.generate_content(
                model=model,
                contents=[full_prompt, pil_for_api],
                config=generation_config
            )
            
            # Parse response
            response_text = response.text
            print(f"📝 Raw response length: {len(response_text)} chars")
            
            detections = self._parse_json_response(response_text)
            
            # Filter by confidence if needed (Gemini doesn't return confidence, so this is placeholder)
            print(f"✅ Detected {len(detections)} objects")
            
            # Annotate on the FULL-RES original so its pixels line up with the masks.
            annotated_image = pil_full
            if output_mode in ["annotated_image", "both"]:
                annotated_image = self._draw_detections(
                    pil_full, detections, annotation_style,
                    box_thickness, font_size, box_color
                )
                print(f"🎨 Annotations drawn at {orig_width}x{orig_height}")

            # Build per-detection rectangular masks at the original resolution.
            masks_tensor = self._create_box_masks((orig_width, orig_height), detections)
            print(f"🟦 Mask tensor: {tuple(masks_tensor.shape)}")

            # Union mask = max across batch dim, single (1, H, W) covering every box.
            if masks_tensor.shape[0] > 0:
                union_mask = masks_tensor.amax(dim=0, keepdim=True)
            else:
                union_mask = torch.zeros((1, orig_height, orig_width), dtype=torch.float32)
            print(f"🔗 Union mask: shape={tuple(union_mask.shape)}, "
                  f"coverage={(union_mask > 0.5).float().mean().item():.3%}")

            # Convert annotated image back to tensor
            output_tensor = self._pil_to_tensor(annotated_image)

            # Format JSON output
            detections_json = json.dumps(detections, indent=2)

            # Create summary
            object_counts = {}
            for det in detections:
                label = det.get('label', 'unknown')
                object_counts[label] = object_counts.get(label, 0) + 1

            summary = f"Detected {len(detections)} objects:\n"
            for label, count in sorted(object_counts.items(), key=lambda x: x[1], reverse=True):
                summary += f"  • {label}: {count}\n"

            print(f"✅ Object detection complete!")

            return (output_tensor, masks_tensor, union_mask, detections_json, summary)

        except Exception as e:
            print(f"❌ Error in object detection: {e}")
            print(traceback.format_exc())

            # Build a fallback at the input image's resolution so downstream nodes
            # (mask compositors, etc.) still get a shape they can consume.
            try:
                fallback_w, fallback_h = self._tensor_to_pil(image).size
            except Exception:
                fallback_w, fallback_h = 512, 512

            error_img = Image.new('RGB', (fallback_w, fallback_h), color=(128, 0, 0))
            draw = ImageDraw.Draw(error_img)
            draw.text((10, 10), f"Error: {str(e)[:100]}", fill=(255, 255, 255))

            error_tensor = self._pil_to_tensor(error_img)
            empty_mask = torch.zeros((1, fallback_h, fallback_w), dtype=torch.float32)
            empty_union = torch.zeros((1, fallback_h, fallback_w), dtype=torch.float32)
            error_json = json.dumps({"error": str(e)}, indent=2)
            error_summary = f"Detection failed: {str(e)}"

            return (error_tensor, empty_mask, empty_union, error_json, error_summary)


# Node registration
NODE_CLASS_MAPPINGS = {
    "GeminiObjectDetection": GeminiObjectDetection
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GeminiObjectDetection": "🔍 Gemini Object Detection"
}

__version__ = "1.4.3"
print(f"🔍 Gemini Object Detection Node v{__version__} loaded!")