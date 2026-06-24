"""
ComfyUI Node for Google Gemini Image Segmentation
Segment objects and return detailed masks using Gemini 2.5+
Version 1.0.0
"""

import os
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import json
import traceback
import re
import base64
from io import BytesIO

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
    print("✅ Google Gen AI library loaded for Segmentation")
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


class GeminiSegmentation:
    """
    ComfyUI node for image segmentation using Google's Gemini 2.5+ models
    Returns segmentation masks with bounding boxes and labels
    """
    
    # Segmentation model availability as of 2026-04:
    #  • Gemini 2.5 Pro/Flash — native pixel masks supported (recommended).
    #  • Gemini Robotics-ER 1.6 — specialized spatial model, strong mask fidelity.
    #  • Gemini 3.x — per Google's own docs, does NOT return pixel masks.
    #    Included here for box-only fallback; masks will be empty.
    #  • 3.5 Flash / 3.1 Flash Lite added 2026-06-08 — box-only like the other 3.x.
    SEGMENTATION_MODELS = [
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "gemini-robotics-er-1.6",
        "gemini-3.5-flash",
        "gemini-3.1-pro-preview",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
    ]
    
    # Visualization modes
    VIZ_MODES = ["overlay", "masks_only", "side_by_side", "all"]
    
    # Mask colors
    COLOR_MODES = ["random", "class_based", "single_color"]
    
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "Input image for segmentation"
                }),
                "model": (s.SEGMENTATION_MODELS, {
                    "default": "gemini-2.5-pro",
                    "tooltip": (
                        "Pick 2.5 Pro for best masks (default). "
                        "Robotics-ER 1.6 = Google's specialized spatial model. "
                        "Gemini 3.x does NOT return pixel masks — boxes only."
                    )
                }),
                "segmentation_prompt": ("STRING", {
                    "multiline": True,
                    "default": "Give the segmentation masks for all objects.",
                    "tooltip": "Describe what to segment (e.g., 'Segment all people and vehicles')"
                }),
                "visualization_mode": (s.VIZ_MODES, {
                    "default": "overlay",
                    "tooltip": "How to visualize the segmentation results"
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
                    "tooltip": "Use descriptive labels"
                }),
                "mask_confidence_threshold": ("INT", {
                    "default": 127,
                    "min": 0,
                    "max": 255,
                    "tooltip": "Binarization threshold for masks (127 = midpoint)"
                }),
                "overlay_alpha": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": "Transparency of mask overlay (0 = transparent, 1 = opaque)"
                }),
                "color_mode": (s.COLOR_MODES, {
                    "default": "random",
                    "tooltip": "How to color different segments"
                }),
                "single_color": ("STRING", {
                    "default": "#00FF00",
                    "tooltip": "Color for single_color mode (hex)"
                }),
                "draw_boxes": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Draw bounding boxes around segments"
                }),
                "draw_labels": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Draw text labels on segments"
                }),
                "temperature": ("FLOAT", {
                    "default": 0.2,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.1,
                    "tooltip": "Model temperature"
                }),
            }
        }
    
    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK", "MASK", "STRING", "STRING")
    RETURN_NAMES = ("visualization", "raw_masks", "comfy_masks", "union_mask", "segments_json", "summary")
    FUNCTION = "segment_image"
    OUTPUT_NODE = False
    CATEGORY = "AI/Image Analysis/Google"
    NODE_DISPLAY_NAME = "🎭 Gemini Segmentation"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        """Cache key — re-run only if image, seed, or any param actually changed."""
        return _hash_inputs(**kwargs)
    
    def __init__(self):
        self.client = None
        self.last_api_key = None
        print("🎭 Gemini Segmentation Node initialized")
    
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
            print("✅ Gemini client initialized for segmentation")
    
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
    
    def _parse_json_response(self, text: str) -> list:
        """Extract JSON from response text with better error handling"""
        # Remove markdown code blocks
        text = re.sub(r'```json\s*', '', text)
        text = re.sub(r'```\s*', '', text)
        text = text.strip()
        
        # Try direct parse first
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            print(f"⚠️  Initial JSON parse failed: {e}")
            
            # Try to find JSON array in text
            match = re.search(r'\[.*\]', text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError as e2:
                    print(f"⚠️  Regex extracted JSON also failed: {e2}")
            
            # Try to fix common JSON issues
            # Sometimes the response has trailing commas or incomplete strings
            try:
                # Remove trailing commas before closing brackets
                fixed_text = re.sub(r',\s*]', ']', text)
                fixed_text = re.sub(r',\s*}', '}', fixed_text)
                return json.loads(fixed_text)
            except json.JSONDecodeError:
                pass
            
            # If all else fails, try to extract just the boxes without masks
            print("⚠️  Attempting to extract basic detection data without masks...")
            try:
                # Look for box_2d patterns
                box_pattern = r'"box_2d"\s*:\s*\[([^\]]+)\]'
                label_pattern = r'"label"\s*:\s*"([^"]+)"'
                
                boxes = re.findall(box_pattern, text)
                labels = re.findall(label_pattern, text)
                
                if boxes and labels:
                    segments = []
                    for box_str, label in zip(boxes, labels):
                        coords = [float(x.strip()) for x in box_str.split(',')]
                        segments.append({
                            "box_2d": coords,
                            "label": label,
                            "mask": None  # No mask available
                        })
                    print(f"✅ Extracted {len(segments)} segments without masks")
                    return segments
            except Exception as e3:
                print(f"⚠️  Fallback extraction failed: {e3}")
            
            # Save problematic response for debugging
            print(f"❌ Could not parse response. First 500 chars:")
            print(text[:500])
            raise ValueError(f"Could not parse JSON from response. Error: {e}")
    
    def _decode_mask(self, mask_data, box: list, threshold: int) -> np.ndarray:
        """Decode base64 PNG mask and binarize"""
        try:
            # Handle different mask data formats
            if mask_data is None:
                raise ValueError("Mask data is None")
            
            # Debug: print mask data type and structure
            print(f"   🔍 Mask data type: {type(mask_data)}")
            
            # If it's already bytes
            if isinstance(mask_data, bytes):
                mask_bytes = mask_data
                print(f"   ✅ Mask is bytes, length: {len(mask_bytes)}")
            # If it's a string with data URI
            elif isinstance(mask_data, str):
                print(f"   📝 Mask is string, length: {len(mask_data)}")
                if mask_data.startswith('data:image/png;base64,'):
                    mask_data = mask_data[len('data:image/png;base64,'):]
                    print(f"   🔧 Removed data URI prefix")
                elif mask_data.startswith('data:image/'):
                    # Handle other image formats
                    match = re.match(r'data:image/[^;]+;base64,(.+)', mask_data)
                    if match:
                        mask_data = match.group(1)
                        print(f"   🔧 Removed image data URI prefix")
                
                print(f"   📝 After cleanup: {mask_data[:100]}...")
                # Decode base64 string
                mask_bytes = base64.b64decode(mask_data)
                print(f"   ✅ Decoded to {len(mask_bytes)} bytes")
            # If it's a dict (sometimes API returns structured data)
            elif isinstance(mask_data, dict):
                print(f"   📦 Mask is dict with keys: {list(mask_data.keys())}")
                if 'data' in mask_data:
                    mask_bytes = base64.b64decode(mask_data['data'])
                elif 'inline_data' in mask_data and isinstance(mask_data['inline_data'], dict):
                    if 'data' in mask_data['inline_data']:
                        mask_bytes = base64.b64decode(mask_data['inline_data']['data'])
                    else:
                        mask_bytes = mask_data['inline_data']
                else:
                    raise ValueError(f"Unknown mask dict format: {list(mask_data.keys())}")
                print(f"   ✅ Extracted from dict, {len(mask_bytes)} bytes")
            else:
                raise ValueError(f"Unexpected mask data type: {type(mask_data)}")
            
            # Open as image
            mask_image = Image.open(BytesIO(mask_bytes))
            print(f"   🖼️  Opened as image: {mask_image.size}, mode: {mask_image.mode}")
            
            # Convert to grayscale numpy array
            mask_array = np.array(mask_image.convert('L'))
            
            # Binarize at threshold
            binary_mask = (mask_array > threshold).astype(np.uint8) * 255
            print(f"   ✅ Binarized mask: {binary_mask.shape}, unique values: {np.unique(binary_mask)}")
            
            return binary_mask
            
        except Exception as e:
            print(f"   ❌ Mask decode error: {e}")
            print(f"   Mask data type: {type(mask_data)}")
            if isinstance(mask_data, str):
                print(f"   Mask data length: {len(mask_data)}")
                print(f"   First 200 chars: {mask_data[:200]}")
            elif isinstance(mask_data, dict):
                print(f"   Dict keys: {list(mask_data.keys())}")
                for key, value in list(mask_data.items())[:3]:
                    print(f"     {key}: {type(value)} = {str(value)[:100]}")
            raise
    
    def _hex_to_rgb(self, hex_color: str) -> tuple:
        """Convert hex color to RGB tuple"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
    
    def _generate_color(self, index: int, mode: str, single_color: str) -> tuple:
        """Generate color for segment"""
        if mode == "single_color":
            return self._hex_to_rgb(single_color)
        elif mode == "class_based":
            # Fixed colors per class (would need class mapping)
            colors = [
                (255, 0, 0), (0, 255, 0), (0, 0, 255),
                (255, 255, 0), (255, 0, 255), (0, 255, 255),
                (128, 0, 0), (0, 128, 0), (0, 0, 128)
            ]
            return colors[index % len(colors)]
        else:  # random
            np.random.seed(index * 42)
            return tuple(np.random.randint(50, 255, 3).tolist())
    
    def _create_overlay(self, original: Image.Image, segments: list,
                       alpha: float, color_mode: str, single_color: str,
                       threshold: int, draw_boxes: bool, draw_labels: bool) -> Image.Image:
        """Create overlay visualization of segments."""
        overlay = original.copy().convert('RGBA')
        mask_layer = Image.new('RGBA', original.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(mask_layer)

        width, height = original.size

        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        except Exception:
            font = ImageFont.load_default()

        for i, segment in enumerate(segments):
            box = segment.get('box_2d', [])
            if len(box) != 4:
                continue

            y0 = max(0, min(height, int(box[0] / 1000 * height)))
            x0 = max(0, min(width,  int(box[1] / 1000 * width)))
            y1 = max(0, min(height, int(box[2] / 1000 * height)))
            x1 = max(0, min(width,  int(box[3] / 1000 * width)))
            if y0 >= y1 or x0 >= x1:
                continue

            color = self._generate_color(i, color_mode, single_color)
            color_alpha = color + (int(alpha * 255),)

            if 'mask' in segment and segment['mask'] is not None:
                try:
                    mask_array = self._decode_mask(segment['mask'], box, threshold)
                    box_width, box_height = x1 - x0, y1 - y0
                    mask_resized = Image.fromarray(mask_array).resize(
                        (box_width, box_height), Image.Resampling.LANCZOS
                    )
                    colored_mask = Image.new('RGBA', (box_width, box_height), color_alpha)
                    colored_mask.putalpha(Image.fromarray(np.array(mask_resized)))
                    mask_layer.paste(colored_mask, (x0, y0), colored_mask)
                except Exception as e:
                    print(f"⚠️  Error processing mask {i}: {e}")
            else:
                print(f"ℹ️  No mask data for segment {i}, drawing box only")

            if draw_boxes:
                draw.rectangle([x0, y0, x1, y1], outline=color + (255,), width=3)

            if draw_labels and 'label' in segment:
                label = segment['label']
                bbox = draw.textbbox((x0, y0 - 25), label, font=font)
                draw.rectangle(bbox, fill=color + (200,))
                draw.text((x0, y0 - 25), label, fill=(255, 255, 255), font=font)
        
        # Composite
        result = Image.alpha_composite(overlay, mask_layer)
        return result.convert('RGB')
    
    def _create_comfy_masks(self, size: tuple, segments: list, threshold: int) -> torch.Tensor:
        """Build ComfyUI-protocol mask batch (B, H, W) float32, values 0.0-1.0.

        One mask per segment, each at the canvas (size=(W, H)) resolution. Box
        coordinates are clamped to the canvas BEFORE resizing the mask PNG so we
        never hit a numpy broadcast error when Gemini returns a box that extends
        past the image edge.
        """
        width, height = size
        all_masks = []

        # Only collect masks with actual content. Padding the batch with empty
        # all-zero masks crashes downstream nodes that compute per-mask bboxes
        # (e.g. KJNodes Crop → ZeroDivisionError on w/h of an empty mask).
        for i, segment in enumerate(segments):
            box = segment.get('box_2d', [])
            if len(box) != 4 or 'mask' not in segment or segment['mask'] is None:
                continue

            y0 = max(0, min(height, int(box[0] / 1000 * height)))
            x0 = max(0, min(width,  int(box[1] / 1000 * width)))
            y1 = max(0, min(height, int(box[2] / 1000 * height)))
            x1 = max(0, min(width,  int(box[3] / 1000 * width)))
            box_width, box_height = x1 - x0, y1 - y0
            if box_width <= 0 or box_height <= 0:
                continue

            try:
                mask_array = self._decode_mask(segment['mask'], box, threshold)
                mask_img = Image.fromarray(mask_array)
                mask_resized = mask_img.resize((box_width, box_height), Image.Resampling.BILINEAR)
                full_mask = np.zeros((height, width), dtype=np.float32)
                full_mask[y0:y1, x0:x1] = np.array(mask_resized).astype(np.float32) / 255.0
                if full_mask.max() == 0:
                    continue  # skip masks that are zero after decode/resize
                all_masks.append(full_mask)
                print(f"✅ ComfyUI mask {i}: shape={full_mask.shape}, "
                      f"range=[{full_mask.min():.2f},{full_mask.max():.2f}], "
                      f"box=({x0},{y0})-({x1},{y1})")
            except Exception as e:
                print(f"⚠️  Error creating ComfyUI mask {i}: {e}")

        if all_masks:
            masks_tensor = torch.from_numpy(np.stack(all_masks, axis=0))
            print(f"📦 Mask batch: {tuple(masks_tensor.shape)} (skipped {len(segments) - len(all_masks)} empty)")
            return masks_tensor
        # Single zero mask placeholder so downstream still receives a valid (1, H, W) tensor.
        print(f"📦 No usable masks ({len(segments)} segments had none); returning single zero mask.")
        return torch.zeros((1, height, width), dtype=torch.float32)

    def _create_masks_only(self, size: tuple, segments: list, threshold: int) -> Image.Image:
        """Render segmentation masks on a black canvas, one grayscale intensity per segment."""
        width, height = size
        masks_img = Image.new('RGB', size, (0, 0, 0))

        for i, segment in enumerate(segments):
            box = segment.get('box_2d', [])
            if len(box) != 4 or 'mask' not in segment or segment['mask'] is None:
                continue

            y0 = max(0, min(height, int(box[0] / 1000 * height)))
            x0 = max(0, min(width,  int(box[1] / 1000 * width)))
            y1 = max(0, min(height, int(box[2] / 1000 * height)))
            x1 = max(0, min(width,  int(box[3] / 1000 * width)))
            if y0 >= y1 or x0 >= x1:
                continue

            try:
                mask_array = self._decode_mask(segment['mask'], box, threshold)
                box_width, box_height = x1 - x0, y1 - y0
                mask_l = Image.fromarray(mask_array).resize(
                    (box_width, box_height), Image.Resampling.LANCZOS
                )
                intensity = 50 + (i * 40) % 200
                colored = Image.new('RGB', (box_width, box_height), (intensity, intensity, intensity))
                masks_img.paste(colored, (x0, y0), mask_l)
            except Exception as e:
                print(f"⚠️  Error processing mask {i}: {e}")

        return masks_img
    
    def segment_image(self, image, model, segmentation_prompt, visualization_mode,
                     seed=0, use_descriptive_labels=True, mask_confidence_threshold=127,
                     overlay_alpha=0.5, color_mode="random", single_color="#00FF00",
                     draw_boxes=True, draw_labels=True, temperature=0.2):
        """
        Segment objects in image using Gemini 2.5+
        """
        print(f"🎭 Starting Gemini Segmentation")
        
        try:
            # Initialize client
            self._initialize_client()
            
            # Keep the original full-res image for masks + visualizations.
            # Segmentation is response-heavy (every segment ships a base64 PNG mask),
            # so we use a much tighter API-side resize than detection. Above ~1280 px,
            # response time and token usage spike without measurable accuracy gains —
            # see Google's segmentation cookbook which targets ~1024 input.
            # box_2d coords come back 0-1000 normalized, so projecting onto pil_full is lossless.
            pil_full = self._tensor_to_pil(image)
            orig_width, orig_height = pil_full.size
            print(f"📸 Image size: {orig_width}x{orig_height}")

            API_RESIZE_TRIGGER = 1280  # if the longest side exceeds this we downsize for the API
            API_TARGET_MAX = 1024      # longest side of the image actually sent to Gemini
            if max(orig_width, orig_height) > API_RESIZE_TRIGGER:
                ratio = API_TARGET_MAX / max(orig_width, orig_height)
                api_w = int(orig_width * ratio)
                api_h = int(orig_height * ratio)
                pil_for_api = pil_full.resize((api_w, api_h), Image.Resampling.LANCZOS)
                print(f"📐 Resized for API: {api_w}x{api_h} (segmentation responses are heavy at high-res)")
            else:
                pil_for_api = pil_full
            
            # Gemini 3.x does not return native pixel masks — request boxes+labels only
            # and let the mask field stay absent. 2.5 / Robotics-ER still return masks.
            is_three_x = model.startswith("gemini-3")
            label_kind = 'descriptive label' if use_descriptive_labels else 'class name'

            if is_three_x:
                full_prompt = f"""{segmentation_prompt}
Output a JSON array. Each entry must contain:
- "box_2d": [y0, x0, y1, x1] using 0-1000 normalized coordinates
- "label": {label_kind}

Return ONLY the JSON array, no prose, no code fences."""
                print(f"ℹ️  {model} does not produce pixel masks — running in box-only mode.")
            else:
                full_prompt = f"""{segmentation_prompt}
Output a JSON array. Each entry must contain:
- "box_2d": [y0, x0, y1, x1] using 0-1000 normalized coordinates
- "mask": a base64-encoded PNG of the segmentation mask, cropped to the box
- "label": {label_kind}

Return ONLY the JSON array, no prose, no code fences."""
            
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
            # come back in 0-1000 normalized space and project cleanly back onto pil_full)
            print(f"🎯 Segmenting with {model}...")
            response = self.client.models.generate_content(
                model=model,
                contents=[full_prompt, pil_for_api],
                config=generation_config
            )
            
            # Parse response
            response_text = response.text
            print(f"📝 Raw response length: {len(response_text)} chars")
            
            segments = self._parse_json_response(response_text)
            print(f"✅ Segmented {len(segments)} objects")
            
            # Debug: Print first segment structure
            if segments:
                print(f"🔍 First segment structure:")
                first_seg = segments[0]
                for key, value in first_seg.items():
                    if key == 'mask':
                        print(f"   {key}: {type(value)} (length: {len(str(value)) if value else 0})")
                    else:
                        print(f"   {key}: {value}")
            
            # All outputs are built at the ORIGINAL resolution (pil_full).
            comfy_masks = self._create_comfy_masks(pil_full.size, segments, mask_confidence_threshold)

            # Create visualizations based on mode
            if visualization_mode == "overlay":
                viz_image = self._create_overlay(
                    pil_full, segments, overlay_alpha, color_mode,
                    single_color, mask_confidence_threshold, draw_boxes, draw_labels
                )
                masks_image = self._create_masks_only(pil_full.size, segments, mask_confidence_threshold)

            elif visualization_mode == "masks_only":
                viz_image = self._create_masks_only(pil_full.size, segments, mask_confidence_threshold)
                masks_image = viz_image.copy()

            elif visualization_mode == "side_by_side":
                overlay = self._create_overlay(
                    pil_full, segments, overlay_alpha, color_mode,
                    single_color, mask_confidence_threshold, draw_boxes, draw_labels
                )
                masks = self._create_masks_only(pil_full.size, segments, mask_confidence_threshold)

                # Create side-by-side at original resolution
                viz_image = Image.new('RGB', (pil_full.width * 2, pil_full.height))
                viz_image.paste(overlay, (0, 0))
                viz_image.paste(masks, (pil_full.width, 0))
                masks_image = masks

            else:  # all
                overlay = self._create_overlay(
                    pil_full, segments, overlay_alpha, color_mode,
                    single_color, mask_confidence_threshold, draw_boxes, draw_labels
                )
                masks = self._create_masks_only(pil_full.size, segments, mask_confidence_threshold)

                # 2x2 grid at original resolution
                viz_image = Image.new('RGB', (pil_full.width * 2, pil_full.height * 2))
                viz_image.paste(pil_full, (0, 0))
                viz_image.paste(overlay, (pil_full.width, 0))
                viz_image.paste(masks, (0, pil_full.height))
                
                # Fourth panel: bounding boxes only (at original resolution)
                boxes_only = pil_full.copy()
                draw = ImageDraw.Draw(boxes_only)
                for segment in segments:
                    box = segment.get('box_2d', [])
                    if len(box) == 4:
                        y0 = int(box[0] / 1000 * pil_full.height)
                        x0 = int(box[1] / 1000 * pil_full.width)
                        y1 = int(box[2] / 1000 * pil_full.height)
                        x1 = int(box[3] / 1000 * pil_full.width)
                        draw.rectangle([x0, y0, x1, y1], outline=(0, 255, 0), width=3)

                viz_image.paste(boxes_only, (pil_full.width, pil_full.height))
                masks_image = masks
            
            # Convert to tensors
            viz_tensor = self._pil_to_tensor(viz_image)
            masks_tensor = self._pil_to_tensor(masks_image)

            # Union mask = element-wise max across the batch dim → single (1, H, W) mask
            # marking every pixel covered by ANY segment. Useful for bulk inpainting.
            if comfy_masks.shape[0] > 0:
                union_mask = comfy_masks.amax(dim=0, keepdim=True)
            else:
                union_mask = torch.zeros((1, pil_full.height, pil_full.width), dtype=torch.float32)
            print(f"🔗 Union mask: shape={tuple(union_mask.shape)}, "
                  f"coverage={(union_mask > 0.5).float().mean().item():.3%}")

            # Format JSON output (remove actual mask data for readability)
            segments_output = []
            for seg in segments:
                seg_copy = seg.copy()
                if 'mask' in seg_copy:
                    seg_copy['mask'] = f"<base64 data: {len(seg_copy['mask'])} chars>"
                segments_output.append(seg_copy)
            
            segments_json = json.dumps(segments_output, indent=2)
            
            # Create summary
            summary = f"Segmented {len(segments)} objects:\n\n"
            for i, seg in enumerate(segments, 1):
                label = seg.get('label', 'unknown')
                box = seg.get('box_2d', [])
                summary += f"{i}. {label}\n"
                if len(box) == 4:
                    summary += f"   Box: [{box[0]}, {box[1]}, {box[2]}, {box[3]}]\n"
            
            print(f"✅ Segmentation complete!")
            
            return (viz_tensor, masks_tensor, comfy_masks, union_mask, segments_json, summary)
        
        except Exception as e:
            print(f"❌ Error in segmentation: {e}")
            print(traceback.format_exc())
            
            # Return error image
            error_img = Image.new('RGB', (512, 512), color=(128, 0, 0))
            draw = ImageDraw.Draw(error_img)
            
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
            except:
                font = ImageFont.load_default()
            
            error_text = f"Segmentation Error:\n{str(e)[:200]}"
            draw.text((10, 10), error_text, fill=(255, 255, 255), font=font)
            
            error_tensor = self._pil_to_tensor(error_img)
            error_json = json.dumps({"error": str(e), "traceback": traceback.format_exc()}, indent=2)
            error_summary = f"Segmentation failed: {str(e)}"
            
            # Create empty masks for error case
            empty_mask = torch.zeros((1, 512, 512), dtype=torch.float32)
            empty_union = torch.zeros((1, 512, 512), dtype=torch.float32)

            return (error_tensor, error_tensor, empty_mask, empty_union, error_json, error_summary)


# Node registration
NODE_CLASS_MAPPINGS = {
    "GeminiSegmentation": GeminiSegmentation
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "GeminiSegmentation": "🎭 Gemini Segmentation"
}

__version__ = "1.4.3"
print(f"🎭 Gemini Segmentation Node v{__version__} loaded!")