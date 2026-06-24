
"""
ComfyUI Node for Google Gemini 2.5 Flash Image Preview (Nano Banana)
Image generation and editing using Google's latest multimodal model
Version 2.5.0 - ENHANCED ERROR HANDLING & AUTO-RECOVERY
"""

import os
import sys
import torch
import numpy as np
from PIL import Image
from io import BytesIO
import json
import traceback
import time
from typing import Optional, Tuple, Dict, Any, List

# Try to load dotenv for API key management.
# __init__.py already loads the .env next to this file; this block is a safety net
# for the case where the module is imported standalone (e.g. unit tests).
try:
    from dotenv import load_dotenv
    from pathlib import Path as _Path
    _env_path = _Path(__file__).parent / ".env"
    if _env_path.exists():
        load_dotenv(_env_path, override=False)
        print(f"✅ Loaded environment variables from {_env_path}")
    else:
        load_dotenv(override=False)
except ImportError:
    print("ℹ️  python-dotenv not installed. Using system environment variables only.")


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

# Import the correct Google Gen AI library
try:
    from google import genai
    from google.genai import types
    print("✅ Google Gen AI library loaded successfully (v2.5.0 ENHANCED)")
except ImportError as e:
    print("❌ The 'google-genai' package is not installed.")
    print("   Please install it by running: pip install google-genai")
    print("   Note: This is different from 'google-generativeai' - make sure to use 'google-genai'")
    raise ImportError("google-genai is required for this node.") from e


class NanoBanana:
    """
    A ComfyUI node to interact with Google's Gemini 'Nano Banana' model
    (gemini-2.5-flash-image-preview) for image generation and editing.
    
    v2.5.0 - ENHANCED: Automatic error recovery, smart validation, and fallback strategies
    """
    
    # Available models with image generation capability
    # 3.x GA image models added 2026-06-08 (gemini-3-pro-image, gemini-3.1-flash-image).
    # `gemini-2.5-flash-image` is the GA successor to `…-image-preview` (kept in list).
    IMAGE_MODELS = [
        "gemini-3-pro-image",
        "gemini-3.1-flash-image",
        "gemini-2.5-flash-image",
        "gemini-2.5-flash-image-preview",
        "gemini-2.0-flash-exp",
    ]
    
    # Supported image sizes (aspect ratios)
    IMAGE_SIZES = {
        "1:1 Square": (1024, 1024),
        "16:9 Landscape": (1792, 1024),
        "9:16 Portrait": (1024, 1792),
        "4:3 Classic": (1024, 768),
        "3:4 Portrait Classic": (768, 1024),
        "Custom 512x512": (512, 512),
        "Custom 768x768": (768, 768),
        "Custom 1536x1536": (1536, 1536),
    }
    
    # Validation modes
    VALIDATION_MODES = ["auto_fix", "strict", "permissive"]
    
    @classmethod
    def IS_CHANGED(cls, **kwargs):
        """Cache key — re-run only if image, seed, or any param actually changed.
        Previously returned time.time() which forced re-execution on every queue."""
        return _hash_inputs(**kwargs)

    @classmethod
    def INPUT_TYPES(s):
        """Define the input parameters for the node"""
        
        # Safety level options
        safety_levels = ["BLOCK_NONE", "BLOCK_ONLY_HIGH", "BLOCK_LOW_AND_ABOVE", "BLOCK_MEDIUM_AND_ABOVE"]
        
        return {
            "required": {
                "model": (s.IMAGE_MODELS, {
                    "default": "gemini-2.5-flash-image",
                    "tooltip": "Select the Gemini model to use for image generation"
                }),
                "prompt": ("STRING", {
                    "multiline": True,
                    "dynamicPrompts": True,
                    "default": "A photorealistic portrait of a majestic snow leopard resting on a rocky mountain ledge at sunset, with golden hour lighting highlighting its spotted fur. The background shows a dramatic mountain landscape with soft bokeh. Captured with an 85mm lens.",
                    "tooltip": "Describe the image you want to generate. Be descriptive and specific."
                }),
                "image_size": (list(s.IMAGE_SIZES.keys()), {
                    "default": "1:1 Square",
                    "tooltip": "Choose the output image size/aspect ratio"
                }),
                "temperature": ("FLOAT", {
                    "default": 0.9,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.1,
                    "tooltip": "Controls randomness in generation. Higher = more creative, Lower = more consistent"
                }),
                "seed": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 0xffffffffffffffff,
                    "tooltip": "Set to -1 for random seed, or use a specific value for reproducible results"
                }),
                "resize_mode": (["stretch", "crop", "pad"], {
                    "default": "crop",
                    "tooltip": "How to resize input images: stretch (distort), crop (maintain aspect), pad (add borders)"
                }),
            },
            "optional": {
                "custom_width": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 2048,
                    "step": 64,
                    "tooltip": "Custom width (0 = use image_size preset). Overrides image_size if set."
                }),
                "custom_height": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 2048,
                    "step": 64,
                    "tooltip": "Custom height (0 = use image_size preset). Overrides image_size if set."
                }),
                "image_1": ("IMAGE", {
                    "tooltip": "Optional: Primary image for editing, style transfer, or main composition element"
                }),
                "image_2": ("IMAGE", {
                    "tooltip": "Optional: Secondary image for style reference, composition, or comparison"
                }),
                "image_3": ("IMAGE", {
                    "tooltip": "Optional: Third image for additional reference or composition element"
                }),
                "image_4": ("IMAGE", {
                    "tooltip": "Optional: Fourth image for extra reference material or composition"
                }),
                "image_for_editing": ("IMAGE", {
                    "tooltip": "Optional: Legacy input - same as image_1 (for backward compatibility). Use this for simple image editing."
                }),
                # NOTE: mask_image is NOT supported by Gemini generate_content API
                # Mask-based editing requires Imagen edit_image API (Vertex AI only)
                # Keeping this input for backward compatibility but it will be ignored
                "mask_image": ("IMAGE", {
                    "tooltip": "⚠️ NOT FUNCTIONAL - Mask editing requires Imagen API (Vertex AI only). This input is currently ignored. Use natural language prompts for editing instead."
                }),
                "system_prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Optional: System instructions to guide the model's behavior"
                }),
                "negative_prompt": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "tooltip": "Optional: Describe what you DON'T want in the image"
                }),
                "num_images": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 4,
                    "tooltip": "Number of image variations to generate (1-4)"
                }),
                "enhance_prompt": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Add generation instructions to your prompt. When enabled with images: adds 'GENERATE A NEW IMAGE using the provided reference(s)'. Disable to use your exact prompt."
                }),
                "validation_mode": (s.VALIDATION_MODES, {
                    "default": "auto_fix",
                    "tooltip": "auto_fix: Auto-adjust prompts | strict: Fail on mismatch | permissive: Try anyway"
                }),
                "retry_on_error": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Automatically retry without images if generation fails"
                }),
                "strict_image_mode": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "If True, fail completely rather than generating without input images. Keep False for automatic fallback."
                }),
                "safety_harassment": (safety_levels, {"default": "BLOCK_NONE"}),
                "safety_hate_speech": (safety_levels, {"default": "BLOCK_NONE"}),
                "safety_sexually_explicit": (safety_levels, {"default": "BLOCK_NONE"}),
                "safety_dangerous_content": (safety_levels, {"default": "BLOCK_NONE"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "generation_info")
    FUNCTION = "generate_image"
    OUTPUT_NODE = False
    CATEGORY = "AI/Image Generation/Google"
    NODE_DISPLAY_NAME = "🍌 Nano Banana v2.5 Enhanced"

    def __init__(self):
        """Initialize the node"""
        self.client = None
        self.last_api_key = None
        print("🍌 Nano Banana Node v2.5.0 initialized - ENHANCED ERROR HANDLING")
        
    def _initialize_client(self) -> bool:
        """Initialize or reinitialize the Google Gen AI client from .env / environment vars."""
        resolved = _resolve_api_key("")
        if not resolved:
            raise ValueError(
                "No Google API key found. Set GOOGLE_API_KEY (or GEMINI_API_KEY) "
                "in the .env file next to this node, or export it in your shell."
            )

        if resolved != self.last_api_key:
            try:
                self.client = genai.Client(api_key=resolved)
                self.last_api_key = resolved
                print("✅ Google Gen AI client initialized successfully")
                return True
            except Exception as e:
                raise ValueError(f"Failed to initialize Google Gen AI client: {e}")
        return True

    def _validate_inputs(self, prompt: str, input_images: list, negative_prompt: str = "", 
                        validation_mode: str = "auto_fix") -> Tuple[bool, str, str]:
        """
        Validate that prompt and images are compatible
        Returns: (is_valid, adjusted_prompt, warning_message)
        """
        
        if not input_images or validation_mode == "permissive":
            return True, prompt, ""
        
        # Keywords that suggest image editing/transformation
        editing_keywords = ['edit', 'modify', 'change', 'transform', 'adjust', 'improve', 
                           'enhance', 'fix', 'remove', 'add to', 'combine', 'merge', 'blend',
                           'apply', 'convert', 'alter', 'refine']
        
        # Keywords that suggest pure generation (potentially incompatible with input images)
        generation_keywords = ['create', 'generate', 'make a', 'draw a', 'paint a', 'design a',
                              'imagine', 'picture of', 'scene of', 'illustration of']
        
        prompt_lower = prompt.lower()
        
        # Check if prompt references images
        has_image_reference = any(word in prompt_lower for word in 
            ['this image', 'these images', 'the image', 'the photo', 'the picture', 
             'input', 'reference', 'style of', 'like this', 'similar to', 'based on'])
        
        has_editing_intent = any(word in prompt_lower for word in editing_keywords)
        has_generation_intent = any(word in prompt_lower for word in generation_keywords)
        
        warnings = []
        adjusted_prompt = prompt
        is_valid = True
        
        # Case 1: Images provided but prompt suggests pure generation without reference
        if has_generation_intent and not has_image_reference and not has_editing_intent:
            if validation_mode == "strict":
                is_valid = False
                warnings.append(f"❌ STRICT MODE: {len(input_images)} images provided but prompt doesn't reference them")
                warnings.append("   Disconnect images or modify prompt to reference them")
            elif validation_mode == "auto_fix":
                warnings.append(f"⚠️  Detected {len(input_images)} input images but prompt suggests pure generation")
                
                # Auto-adjust prompt to reference images
                if len(input_images) == 1:
                    adjusted_prompt = f"Using the provided image as reference, {prompt}"
                else:
                    adjusted_prompt = f"Using all {len(input_images)} provided images as references, {prompt}"
                
                warnings.append(f"🔧 Auto-adjusted prompt to reference images")
        
        # Case 2: Multiple images but prompt doesn't acknowledge them
        elif len(input_images) > 1 and not has_image_reference and validation_mode == "auto_fix":
            warnings.append(f"⚠️  {len(input_images)} images provided but prompt doesn't reference them")
            adjusted_prompt = f"Synthesizing elements from all {len(input_images)} provided images: {adjusted_prompt}"
            warnings.append(f"🔧 Adjusted prompt to reference multiple images")
        
        # Case 3: Single image with editing intent but no direct reference
        elif len(input_images) == 1 and has_editing_intent and not has_image_reference and validation_mode == "auto_fix":
            adjusted_prompt = f"Apply the following to the provided image: {adjusted_prompt}"
            warnings.append(f"🔧 Added explicit image reference for editing operation")
        
        warning_message = "\n".join(warnings) if warnings else ""
        
        if warning_message:
            print(warning_message)
        
        return is_valid, adjusted_prompt, warning_message

    def _prepare_prompt(self, prompt: str, negative_prompt: str = "", system_prompt: str = "", 
                       enhance_prompt: bool = True, num_input_images: int = 0) -> str:
        """Prepare and enhance the prompt for better image generation"""
        
        # Build the full prompt
        full_prompt = []
        
        # Add system prompt if provided
        if system_prompt and system_prompt.strip():
            full_prompt.append(system_prompt.strip())
            full_prompt.append("\n")
        
        # Only add enhancement if enabled
        if enhance_prompt:
            # CRITICAL: Explicitly request image generation when images are provided
            # The API needs to know you want an image output, not just analysis
            if num_input_images > 0:
                # With input images - make it clear we want a NEW image generated
                full_prompt.append("GENERATE A NEW IMAGE using the provided reference image(s).")
                full_prompt.append("Create a high-quality, detailed image that incorporates the reference(s).")
            else:
                # Without input images - standard text-to-image
                full_prompt.append("Generate a high-quality, detailed image based on the following description:")
            
            full_prompt.append("\n")
        
        # Add main prompt (always included)
        full_prompt.append(prompt.strip())
        
        # Add negative prompt if provided
        if negative_prompt and negative_prompt.strip():
            full_prompt.append(f"\n\nAvoid including: {negative_prompt.strip()}")
        
        return " ".join(full_prompt)
    
    def _tensor_to_pil(self, tensor: torch.Tensor) -> Image.Image:
        """Convert ComfyUI tensor to PIL Image"""
        # Ensure we're working with the right shape
        if len(tensor.shape) == 4:
            tensor = tensor[0]
        
        # Convert from 0-1 float to 0-255 uint8
        i = 255. * tensor.cpu().numpy()
        img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))
        
        # Handle different channel configurations
        if img.mode not in ['RGB', 'RGBA']:
            img = img.convert('RGB')
        
        return img
    
    def _pil_to_tensor(self, pil_image: Image.Image) -> torch.Tensor:
        """Convert PIL Image to ComfyUI tensor format"""
        # Convert to RGB if needed
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        
        # Convert to numpy array and normalize to 0-1
        numpy_image = np.array(pil_image).astype(np.float32) / 255.0
        
        # Add batch dimension
        tensor = torch.from_numpy(numpy_image).unsqueeze(0)
        
        return tensor

    def _resize_image_intelligent(self, image: Image.Image, target_width: int, target_height: int, 
                                 mode: str = "crop") -> Image.Image:
        """
        Intelligently resize image to target dimensions
        
        Args:
            image: PIL Image to resize
            target_width: Target width
            target_height: Target height
            mode: 'stretch', 'crop', or 'pad'
        
        Returns:
            Resized PIL Image
        """
        original_width, original_height = image.size
        target_aspect = target_width / target_height
        original_aspect = original_width / original_height
        
        if mode == "stretch":
            # Simple stretch (distort to fit)
            return image.resize((target_width, target_height), Image.Resampling.LANCZOS)
        
        elif mode == "crop":
            # Crop to maintain aspect ratio (no distortion)
            if original_aspect > target_aspect:
                # Image is wider than target - crop width
                new_width = int(original_height * target_aspect)
                left = (original_width - new_width) // 2
                image = image.crop((left, 0, left + new_width, original_height))
            else:
                # Image is taller than target - crop height
                new_height = int(original_width / target_aspect)
                top = (original_height - new_height) // 2
                image = image.crop((0, top, original_width, top + new_height))
            
            return image.resize((target_width, target_height), Image.Resampling.LANCZOS)
        
        elif mode == "pad":
            # Pad with borders to maintain aspect ratio (no distortion)
            if original_aspect > target_aspect:
                # Image is wider - scale to width and pad top/bottom
                new_width = target_width
                new_height = int(target_width / original_aspect)
                resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
                
                # Create new image with padding
                result = Image.new('RGB', (target_width, target_height), color=(0, 0, 0))
                paste_y = (target_height - new_height) // 2
                result.paste(resized, (0, paste_y))
                return result
            else:
                # Image is taller - scale to height and pad left/right
                new_height = target_height
                new_width = int(target_height * original_aspect)
                resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
                
                # Create new image with padding
                result = Image.new('RGB', (target_width, target_height), color=(0, 0, 0))
                paste_x = (target_width - new_width) // 2
                result.paste(resized, (paste_x, 0))
                return result
        
        # Fallback to stretch if invalid mode
        return image.resize((target_width, target_height), Image.Resampling.LANCZOS)

    def _collect_input_images(self, image_1=None, image_2=None, image_3=None, image_4=None, 
                             image_for_editing=None, width=1024, height=1024, resize_mode="crop"):
        """Collect and process all input images, handling backward compatibility"""
        input_images = []
        image_info = []
        
        # Handle backward compatibility
        if image_for_editing is not None and image_1 is None:
            image_1 = image_for_editing
            print("🔄 Using image_for_editing as image_1 for backward compatibility")
        
        # Process each image slot
        image_slots = [
            ("image_1", image_1, "Primary image"),
            ("image_2", image_2, "Secondary image"), 
            ("image_3", image_3, "Third image"),
            ("image_4", image_4, "Fourth image")
        ]
        
        for slot_name, image_tensor, description in image_slots:
            if image_tensor is not None:
                try:
                    # Convert tensor to PIL
                    pil_image = self._tensor_to_pil(image_tensor)
                    original_size = pil_image.size
                    
                    # Resize using intelligent method
                    if pil_image.size != (width, height):
                        pil_image = self._resize_image_intelligent(pil_image, width, height, resize_mode)
                        print(f"📐 Resized {slot_name} from {original_size} to {width}x{height} (mode: {resize_mode})")
                    
                    input_images.append(pil_image)
                    image_info.append({
                        "slot": slot_name,
                        "description": description,
                        "size": f"{width}x{height}",
                        "original_size": f"{original_size[0]}x{original_size[1]}",
                        "resize_mode": resize_mode
                    })
                    print(f"✅ Processed {slot_name}: {description}")
                    
                except Exception as e:
                    print(f"⚠️  Error processing {slot_name}: {e}")
                    continue
        
        return input_images, image_info

    def _simplify_prompt(self, prompt: str) -> str:
        """Simplify prompt by removing potentially problematic elements"""
        # Remove explicit image references
        simplified = prompt.replace("reference image", "").replace("input image", "")
        simplified = simplified.replace("these images", "").replace("this image", "")
        simplified = simplified.replace("the image", "").replace("the photo", "")
        simplified = simplified.replace("provided image", "").replace("given image", "")
        simplified = simplified.replace("Using", "").replace("Based on", "")
        
        # Clean up extra whitespace
        simplified = " ".join(simplified.split())
        
        return simplified.strip()

    def _create_image_description_prompt(self, prompt: str, num_images: int) -> str:
        """Convert input images into a text description to include in prompt"""
        if num_images == 0:
            return prompt
        
        if num_images == 1:
            img_context = "[Using 1 reference image for context] "
        else:
            img_context = f"[Using {num_images} reference images for context] "
        
        return img_context + prompt

    def _extract_images_from_response(self, response, width: int, height: int, 
                                     expected_count: int, seed: int) -> Tuple[List[torch.Tensor], List[Dict]]:
        """Extract images from API response"""
        generated_images = []
        generation_info = []
        
        if not response or not response.candidates:
            raise ValueError("No response candidates from API")
        
        for i, candidate in enumerate(response.candidates[:expected_count]):
            image_found = False
            text_response = ""
            
            # Check if content exists
            if not candidate.content or not hasattr(candidate.content, 'parts'):
                print(f"⚠️  Candidate {i+1} has no content or parts")
                continue
            
            # Debug: Print what we received
            print(f"🔍 Candidate {i+1} has {len(candidate.content.parts)} parts")
            
            for part_idx, part in enumerate(candidate.content.parts):
                # Check for text response
                if hasattr(part, 'text') and part.text:
                    text_response = part.text
                    print(f"📝 Part {part_idx+1}: Text response: {text_response[:200]}...")
                
                # Check for inline image data
                elif hasattr(part, 'inline_data') and part.inline_data:
                    print(f"🖼️  Part {part_idx+1}: Found inline_data")
                    try:
                        # Get image data
                        if hasattr(part.inline_data, 'data'):
                            image_data = part.inline_data.data
                        else:
                            image_data = part.inline_data
                        
                        print(f"   Image data size: {len(image_data)} bytes")
                        image = Image.open(BytesIO(image_data))
                        print(f"   Image opened: {image.size}, mode: {image.mode}")
                        
                        # Ensure correct size
                        if image.size != (width, height):
                            image = image.resize((width, height), Image.Resampling.LANCZOS)
                        
                        # Convert to tensor
                        image_tensor = self._pil_to_tensor(image)
                        generated_images.append(image_tensor)
                        image_found = True
                        
                        generation_info.append({
                            "index": i + 1,
                            "seed": seed + i if seed != -1 else "random",
                            "size": f"{width}x{height}",
                            "text": text_response[:100] if text_response else "Image generated successfully"
                        })
                        
                        print(f"✅ Image {i+1} extracted successfully!")
                    except Exception as e:
                        print(f"⚠️  Error extracting image: {e}")
                        import traceback
                        traceback.print_exc()
                else:
                    print(f"❓ Part {part_idx+1}: Unknown part type - {type(part)}")
            
            if not image_found:
                print(f"⚠️  No image found in candidate {i+1}")
                if text_response:
                    print(f"   Model returned text instead: {text_response}")
        
        if not generated_images:
            error_msg = "No images found in API response"
            if text_response:
                error_msg += f". Model returned text: {text_response[:500]}"
            raise ValueError(error_msg)
        
        return generated_images, generation_info

    def _attempt_generation(self, contents, model: str, generation_config, 
                          num_images: int, width: int, height: int, 
                          seed: int, strategy_name: str = "Standard") -> Tuple[List[torch.Tensor], List[Dict]]:
        """Attempt to generate images with the given contents"""
        print(f"🎨 Attempting generation with strategy: {strategy_name}")
        
        all_images = []
        all_info = []
        
        for i in range(num_images):
            # Use a different seed for each image if seed is random
            if seed == -1:
                current_seed = np.random.randint(0, 2**32)
            else:
                current_seed = seed + i
            
            # Make the API call
            response = self.client.models.generate_content(
                model=model,
                contents=contents,
                config=generation_config
            )
            
            # Extract images from response
            images, info = self._extract_images_from_response(response, width, height, 1, current_seed)
            all_images.extend(images)
            all_info.extend(info)
        
        return all_images, all_info

    def _handle_generation_error(self, error: Exception, input_images: list, prompt: str) -> str:
        """Provide helpful error messages with actionable suggestions"""
        
        error_msg = str(error).lower()
        suggestions = []
        
        if 'safety' in error_msg or 'blocked' in error_msg:
            suggestions.append("• Try adjusting safety settings to be less restrictive")
            suggestions.append("• Modify your prompt to avoid potentially flagged content")
            suggestions.append("• Remove or rephrase terms that might trigger content filters")
        
        if input_images and ('invalid' in error_msg or 'mismatch' in error_msg or 'content' in error_msg):
            suggestions.append(f"• {len(input_images)} images were provided - ensure your prompt references them")
            suggestions.append("• Try disconnecting the image inputs for pure text-to-image generation")
            suggestions.append("• Use phrases like 'transform this image' or 'using the reference images'")
            suggestions.append("• Consider using validation_mode='permissive' for more flexible handling")
        
        if not input_images and 'image' in error_msg:
            suggestions.append("• Your prompt might suggest image editing but no images were provided")
            suggestions.append("• Connect an image input or rephrase as a pure generation prompt")
        
        if 'api' in error_msg or 'key' in error_msg or 'auth' in error_msg:
            suggestions.append("• Check that your API key is valid and has image generation permissions")
            suggestions.append("• Verify your API key at: https://aistudio.google.com/apikey")
        
        if 'quota' in error_msg or 'limit' in error_msg or 'rate' in error_msg:
            suggestions.append("• You may have hit API rate limits - wait a moment and try again")
            suggestions.append("• Consider reducing num_images or trying at a different time")
        
        suggestion_text = "\n".join(suggestions) if suggestions else "• No specific suggestions available - check API documentation"
        
        return f"""
❌ Generation Error: {error}

💡 Suggestions to fix:
{suggestion_text}
"""

    def generate_image(self, model, prompt, image_size, temperature, seed, resize_mode,
                      custom_width=0, custom_height=0,
                      image_1=None, image_2=None, image_3=None, image_4=None,
                      image_for_editing=None, mask_image=None, system_prompt="",
                      negative_prompt="", num_images=1, enhance_prompt=True,
                      validation_mode="auto_fix", retry_on_error=True, strict_image_mode=False,
                      safety_harassment="BLOCK_NONE", safety_hate_speech="BLOCK_NONE",
                      safety_sexually_explicit="BLOCK_NONE", safety_dangerous_content="BLOCK_NONE"):
        """
        Generate or edit images using Google's Gemini model
        v2.5.0: Enhanced with automatic error recovery and smart validation
        """
        
        print(f"🎬 Running Nano Banana v2.5.0 - ENHANCED ERROR HANDLING")
        print(f"   Validation mode: {validation_mode} | Retry on error: {retry_on_error}")
        
        try:
            # Initialize client
            self._initialize_client()
            
            # Get image dimensions - prioritize custom dimensions if provided
            if custom_width > 0 and custom_height > 0:
                width, height = custom_width, custom_height
                print(f"📐 Using custom dimensions: {width}x{height}")
            else:
                width, height = self.IMAGE_SIZES[image_size]
                print(f"📐 Using preset dimensions: {width}x{height} ({image_size})")
            
            # Collect and process input images with intelligent resizing
            input_images, image_info = self._collect_input_images(
                image_1=image_1, image_2=image_2, image_3=image_3, image_4=image_4,
                image_for_editing=image_for_editing, width=width, height=height, 
                resize_mode=resize_mode
            )
            
            # Validate inputs and potentially adjust prompt
            is_valid, adjusted_prompt, validation_warning = self._validate_inputs(
                prompt, input_images, negative_prompt, validation_mode
            )
            
            if not is_valid:
                raise ValueError(f"Input validation failed:\n{validation_warning}")
            
            # Use adjusted prompt if validation made changes
            working_prompt = adjusted_prompt if adjusted_prompt != prompt else prompt
            
            # Prepare the full prompt
            full_prompt = self._prepare_prompt(
                working_prompt, negative_prompt, system_prompt, 
                enhance_prompt, len(input_images)
            )
            
            # Build the contents for the request
            if input_images:
                # Multi-image mode: combine prompt with all images
                contents = [full_prompt]
                contents.extend(input_images)
                
                print(f"🖼️  Multi-image mode: {len(input_images)} images, {width}x{height}")
                print(f"📝 Prompt being sent: {full_prompt[:200]}...")
                for info in image_info:
                    print(f"   - {info['slot']}: {info['description']} ({info['size']})")
            else:
                # Pure text-to-image generation
                contents = full_prompt
                print(f"🎨 Text-to-image mode: {width}x{height}")
                print(f"📝 Prompt being sent: {full_prompt[:200]}...")
            
            # Prepare generation config
            # NOTE: response_modalities is not needed for image generation
            # The model automatically returns images when using image generation models
            generation_config = types.GenerateContentConfig(
                temperature=temperature,
                candidate_count=1,
            )
            
            # Strategy 1: Try with original contents
            try:
                generated_images, generation_info = self._attempt_generation(
                    contents=contents,
                    model=model,
                    generation_config=generation_config,
                    num_images=num_images,
                    width=width,
                    height=height,
                    seed=seed,
                    strategy_name="Primary (with all inputs)"
                )
                
                # Add metadata about validation
                if validation_warning:
                    for info in generation_info:
                        info["validation_adjustments"] = validation_warning
                
                # Success!
                final_batch = torch.cat(generated_images, dim=0)
                info_str = json.dumps(generation_info, indent=2)
                
                print(f"✅ Successfully generated {len(generated_images)} image(s)!")
                return (final_batch, info_str)
            
            except Exception as e:
                print(f"⚠️  Primary strategy failed: {e}")
                
                # Check strict_image_mode - if enabled and images were provided, fail immediately
                if strict_image_mode and input_images:
                    print(f"❌ Strict image mode enabled - failing without fallback")
                    error_help = self._handle_generation_error(e, input_images, prompt)
                    print(error_help)
                    raise Exception(f"Generation with input images failed in strict mode: {e}")
                
                # Only attempt fallbacks if retry_on_error is enabled
                if not retry_on_error:
                    raise
                
                error_msg = str(e).lower()
                
                # Check if error is likely related to image/prompt mismatch
                should_retry_without_images = (
                    input_images and 
                    any(keyword in error_msg for keyword in 
                        ['mismatch', 'invalid', 'incompatible', 'content', 'safety', 
                         'image', 'blocked', 'violation'])
                )
                
                if should_retry_without_images:
                    print(f"🔄 Detected potential image/prompt issue, trying fallback strategies...")
                    
                    # Strategy 2: Try with image description instead of actual images
                    try:
                        print(f"🔄 Strategy 2: Text-only with image context")
                        text_with_context = self._create_image_description_prompt(full_prompt, len(input_images))
                        
                        generated_images, generation_info = self._attempt_generation(
                            contents=text_with_context,
                            model=model,
                            generation_config=generation_config,
                            num_images=num_images,
                            width=width,
                            height=height,
                            seed=seed,
                            strategy_name="Fallback (text with image context)"
                        )
                        
                        # Add note about fallback
                        for info in generation_info:
                            info["note"] = f"Generated using fallback strategy (no actual images used, {len(input_images)} were provided)"
                            info["original_error"] = str(e)
                        
                        final_batch = torch.cat(generated_images, dim=0)
                        info_str = json.dumps(generation_info, indent=2)
                        
                        print(f"✅ Fallback strategy 2 succeeded!")
                        return (final_batch, info_str)
                    
                    except Exception as e2:
                        print(f"⚠️  Strategy 2 failed: {e2}")
                    
                    # Strategy 3: Try with pure simplified prompt
                    try:
                        print(f"🔄 Strategy 3: Pure text-to-image (simplified)")
                        simplified = self._simplify_prompt(full_prompt)
                        
                        generated_images, generation_info = self._attempt_generation(
                            contents=simplified,
                            model=model,
                            generation_config=generation_config,
                            num_images=num_images,
                            width=width,
                            height=height,
                            seed=seed,
                            strategy_name="Fallback (simplified text-only)"
                        )
                        
                        # Add note about fallback
                        for info in generation_info:
                            info["note"] = f"Generated using simplified fallback (original prompt references removed)"
                            info["original_error"] = str(e)
                            info["images_were_provided"] = len(input_images)
                        
                        final_batch = torch.cat(generated_images, dim=0)
                        info_str = json.dumps(generation_info, indent=2)
                        
                        print(f"✅ Fallback strategy 3 succeeded!")
                        return (final_batch, info_str)
                    
                    except Exception as e3:
                        print(f"⚠️  Strategy 3 failed: {e3}")
                        print(f"❌ All fallback strategies exhausted")
                
                # If we get here, all strategies failed
                error_help = self._handle_generation_error(e, input_images, prompt)
                print(error_help)
                raise Exception(f"All generation strategies failed. Original error: {e}")
            
        except Exception as e:
            print(f"❌ Critical error in image generation: {e}")
            print(traceback.format_exc())
            
            # Generate helpful error message
            error_help = self._handle_generation_error(e, input_images if 'input_images' in locals() else [], prompt)
            
            # Return error image and detailed info
            width, height = self.IMAGE_SIZES.get(image_size, (1024, 1024))
            error_image = Image.new('RGB', (width, height), color=(128, 0, 0))
            
            # Add error text to image
            from PIL import ImageDraw, ImageFont
            draw = ImageDraw.Draw(error_image)
            error_text = f"Error: {str(e)[:100]}..."
            
            # Try to use a font, fall back to default if not available
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
            except:
                font = ImageFont.load_default()
            
            # Draw error message on image
            draw.text((10, height//2 - 20), "Generation Failed", fill=(255, 255, 255), font=font)
            draw.text((10, height//2 + 10), error_text, fill=(255, 200, 200), font=font)
            
            error_tensor = self._pil_to_tensor(error_image)
            
            error_info = {
                "error": str(e),
                "traceback": traceback.format_exc(),
                "help": error_help,
                "validation_mode": validation_mode if 'validation_mode' in locals() else "unknown",
                "retry_enabled": retry_on_error if 'retry_on_error' in locals() else False,
                "images_provided": len(input_images) if 'input_images' in locals() else 0
            }
            
            return (error_tensor, json.dumps(error_info, indent=2))


# Node registration
NODE_CLASS_MAPPINGS = {
    "NanoBanana": NanoBanana
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NanoBanana": "🍌 Nano Banana v2.5 Enhanced"
}

# Export version info
__version__ = "2.5.0"
__author__ = "ComfyUI Gemini Integration"
print(f"🍌 Nano Banana Node v{__version__} loaded - ENHANCED ERROR HANDLING!")