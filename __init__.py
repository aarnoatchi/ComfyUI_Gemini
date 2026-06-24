"""
ComfyUI Gemini Nodes Suite
- Nano Banana: Image generation and editing
- Object Detection: Spatial understanding and detection
- Segmentation: Advanced object segmentation
Version 2.6.0
"""

import os
import sys
from pathlib import Path

# Add the current directory to the Python path
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

# Version information
__version__ = "2.6.0"
__author__ = "ComfyUI Gemini Integration"

print(f"🍌 Initializing Gemini Nodes Suite v{__version__}")
print("   • Nano Banana (Image Generation)")
print("   • Object Detection")
print("   • Segmentation")

# Clear any cached modules to ensure fresh load
modules_to_clear = [k for k in list(sys.modules.keys()) if 'gemini_' in k and 'nanobanana' in k]
for module in modules_to_clear:
    if module in sys.modules:
        print(f"  Clearing cached module: {module}")
        del sys.modules[module]

def check_and_fix_libraries():
    """Automatically fix library conflicts"""
    print("🔍 Checking for library conflicts...")
    
    needs_fix = False
    has_correct_lib = False
    
    # Check for the incorrect library
    try:
        import google.generativeai
        print("  ⚠️  Found conflicting library: google-generativeai")
        needs_fix = True
    except ImportError:
        pass
    
    # Check for the correct library
    try:
        from google import genai
        has_correct_lib = True
        print("  ✅ google-genai library found")
    except ImportError:
        print("  ⚠️  google-genai not found")
        needs_fix = True
    
    if needs_fix:
        print("\n🔧 Auto-fixing library dependencies...")
        
        import subprocess
        
        # Step 1: Uninstall the wrong library if present
        try:
            import google.generativeai
            print("  📦 Uninstalling google-generativeai...")
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "google-generativeai"], 
                         capture_output=True, text=True, timeout=30)
            if 'google.generativeai' in sys.modules:
                del sys.modules['google.generativeai']
            if 'google' in sys.modules:
                del sys.modules['google']
        except ImportError:
            pass
        
        # Step 2: Install the correct library if not present
        if not has_correct_lib:
            print("  📦 Installing google-genai...")
            result = subprocess.run([sys.executable, "-m", "pip", "install", "google-genai"],
                                  capture_output=True, text=True, timeout=30)
            if result.returncode == 0:
                print("    ✅ Installed google-genai")
            else:
                print(f"    ❌ Failed to install google-genai")
                print("    Please install manually: pip install google-genai")
                return False
        
        # Step 3: Install other required packages
        required_packages = ["python-dotenv", "Pillow"]
        
        for package in required_packages:
            try:
                __import__(package.replace("-", "_"))
                print(f"  ✅ {package} already installed")
            except ImportError:
                print(f"  📦 Installing {package}...")
                subprocess.run([sys.executable, "-m", "pip", "install", package],
                             capture_output=True, text=True, timeout=30)
        
        print("\n✅ Library fixes completed!")
        
        # Try to import again after fixes
        try:
            from google import genai
            print("✅ google-genai now working correctly")
            return True
        except ImportError as e:
            print(f"❌ Still cannot import google-genai after fixes: {e}")
            return False
    
    return True

# Run the automatic fix
libraries_ok = check_and_fix_libraries()

# Try to load dotenv
PLACEHOLDER_KEYS = {"your-api-key-here", "your_api_key_here", "", "changeme"}

try:
    from dotenv import load_dotenv
    env_path = current_dir / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)
        print(f"✅ Loaded environment variables from {env_path}")
    else:
        print("📝 Creating .env template file...")
        with open(env_path, 'w') as f:
            f.write("# Gemini Nodes Suite Configuration\n")
            f.write("# Get your API key from: https://aistudio.google.com/apikey\n")
            f.write("# Either variable works; google-genai reads GOOGLE_API_KEY first.\n")
            f.write("GOOGLE_API_KEY=your-api-key-here\n")
            f.write("# GEMINI_API_KEY=your-api-key-here\n")
        print(f"✅ Created .env template at {env_path}")
        print("⚠️  Please edit .env and add your actual API key!")

    # Strip placeholder values so downstream os.getenv() returns None, not the template string.
    for env_name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val.lower() in PLACEHOLDER_KEYS:
            os.environ.pop(env_name, None)
            print(f"⚠️  {env_name} is still the .env placeholder — ignoring.")
except ImportError:
    print("ℹ️  python-dotenv not installed. API keys must be set via system environment or node input.")

# Initialize mappings
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

# Import all nodes
if libraries_ok:
    # Import Nano Banana (Image Generation)
    try:
        if 'gemini_nanobanana' in sys.modules:
            del sys.modules['gemini_nanobanana']
        
        from .gemini_nanobanana import NODE_CLASS_MAPPINGS as NB_MAPPINGS
        from .gemini_nanobanana import NODE_DISPLAY_NAME_MAPPINGS as NB_DISPLAY
        
        NODE_CLASS_MAPPINGS.update(NB_MAPPINGS)
        NODE_DISPLAY_NAME_MAPPINGS.update(NB_DISPLAY)
        print(f"✅ Nano Banana node loaded successfully!")
    except ImportError as e:
        print(f"⚠️  Failed to load Nano Banana node: {e}")
    
    # Import Object Detection
    try:
        if 'gemini_object_detection' in sys.modules:
            del sys.modules['gemini_object_detection']
        
        from .gemini_object_detection import NODE_CLASS_MAPPINGS as OD_MAPPINGS
        from .gemini_object_detection import NODE_DISPLAY_NAME_MAPPINGS as OD_DISPLAY
        
        NODE_CLASS_MAPPINGS.update(OD_MAPPINGS)
        NODE_DISPLAY_NAME_MAPPINGS.update(OD_DISPLAY)
        print(f"✅ Object Detection node loaded successfully!")
    except ImportError as e:
        print(f"⚠️  Failed to load Object Detection node: {e}")
    
    # Import Segmentation
    try:
        if 'gemini_segmentation' in sys.modules:
            del sys.modules['gemini_segmentation']

        from .gemini_segmentation import NODE_CLASS_MAPPINGS as SEG_MAPPINGS
        from .gemini_segmentation import NODE_DISPLAY_NAME_MAPPINGS as SEG_DISPLAY

        NODE_CLASS_MAPPINGS.update(SEG_MAPPINGS)
        NODE_DISPLAY_NAME_MAPPINGS.update(SEG_DISPLAY)
        print(f"✅ Segmentation node loaded successfully!")
    except ImportError as e:
        print(f"⚠️  Failed to load Segmentation node: {e}")

    # Import Mask Stitch (local — no API call)
    try:
        if 'gemini_mask_stitch' in sys.modules:
            del sys.modules['gemini_mask_stitch']

        from .gemini_mask_stitch import NODE_CLASS_MAPPINGS as MS_MAPPINGS
        from .gemini_mask_stitch import NODE_DISPLAY_NAME_MAPPINGS as MS_DISPLAY

        NODE_CLASS_MAPPINGS.update(MS_MAPPINGS)
        NODE_DISPLAY_NAME_MAPPINGS.update(MS_DISPLAY)
        print(f"✅ Mask Stitch node loaded successfully!")
    except ImportError as e:
        print(f"⚠️  Failed to load Mask Stitch node: {e}")

    # Import Mask Tools (local — no API call)
    try:
        if 'gemini_mask_tools' in sys.modules:
            del sys.modules['gemini_mask_tools']

        from .gemini_mask_tools import NODE_CLASS_MAPPINGS as MT_MAPPINGS
        from .gemini_mask_tools import NODE_DISPLAY_NAME_MAPPINGS as MT_DISPLAY

        NODE_CLASS_MAPPINGS.update(MT_MAPPINGS)
        NODE_DISPLAY_NAME_MAPPINGS.update(MT_DISPLAY)
        print(f"✅ Mask Tools node loaded successfully!")
    except ImportError as e:
        print(f"⚠️  Failed to load Mask Tools node: {e}")

    # Import Batch Refine (Gemini Pro batch detail-refinement)
    try:
        if 'gemini_batch_refine' in sys.modules:
            del sys.modules['gemini_batch_refine']

        from .gemini_batch_refine import NODE_CLASS_MAPPINGS as BR_MAPPINGS
        from .gemini_batch_refine import NODE_DISPLAY_NAME_MAPPINGS as BR_DISPLAY

        NODE_CLASS_MAPPINGS.update(BR_MAPPINGS)
        NODE_DISPLAY_NAME_MAPPINGS.update(BR_DISPLAY)
        print(f"✅ Batch Refine node loaded successfully!")
    except ImportError as e:
        print(f"⚠️  Failed to load Batch Refine node: {e}")

    # Import Image Select (local — no API call)
    try:
        if 'gemini_image_select' in sys.modules:
            del sys.modules['gemini_image_select']

        from .gemini_image_select import NODE_CLASS_MAPPINGS as IS_MAPPINGS
        from .gemini_image_select import NODE_DISPLAY_NAME_MAPPINGS as IS_DISPLAY

        NODE_CLASS_MAPPINGS.update(IS_MAPPINGS)
        NODE_DISPLAY_NAME_MAPPINGS.update(IS_DISPLAY)
        print(f"✅ Image Select node loaded successfully!")
    except ImportError as e:
        print(f"⚠️  Failed to load Image Select node: {e}")

    # Import Separate Mask Components (local — no API call)
    try:
        if 'gemini_mask_components' in sys.modules:
            del sys.modules['gemini_mask_components']

        from .gemini_mask_components import NODE_CLASS_MAPPINGS as MC_MAPPINGS
        from .gemini_mask_components import NODE_DISPLAY_NAME_MAPPINGS as MC_DISPLAY

        NODE_CLASS_MAPPINGS.update(MC_MAPPINGS)
        NODE_DISPLAY_NAME_MAPPINGS.update(MC_DISPLAY)
        print(f"✅ Separate Mask Components node loaded successfully!")
    except ImportError as e:
        print(f"⚠️  Failed to load Separate Mask Components node: {e}")

    # Import Mask Select (local — no API call)
    try:
        if 'gemini_mask_select' in sys.modules:
            del sys.modules['gemini_mask_select']

        from .gemini_mask_select import NODE_CLASS_MAPPINGS as MSEL_MAPPINGS
        from .gemini_mask_select import NODE_DISPLAY_NAME_MAPPINGS as MSEL_DISPLAY

        NODE_CLASS_MAPPINGS.update(MSEL_MAPPINGS)
        NODE_DISPLAY_NAME_MAPPINGS.update(MSEL_DISPLAY)
        print(f"✅ Mask Select node loaded successfully!")
    except ImportError as e:
        print(f"⚠️  Failed to load Mask Select node: {e}")

    # Import Draw Diff Mask (local — no API call)
    try:
        if 'gemini_draw_diff' in sys.modules:
            del sys.modules['gemini_draw_diff']

        from .gemini_draw_diff import NODE_CLASS_MAPPINGS as DD_MAPPINGS
        from .gemini_draw_diff import NODE_DISPLAY_NAME_MAPPINGS as DD_DISPLAY

        NODE_CLASS_MAPPINGS.update(DD_MAPPINGS)
        NODE_DISPLAY_NAME_MAPPINGS.update(DD_DISPLAY)
        print(f"✅ Draw Diff Mask node loaded successfully!")
    except ImportError as e:
        print(f"⚠️  Failed to load Draw Diff Mask node: {e}")

    # Import Garment Auto Crop (local — no API call)
    try:
        if 'gemini_garment_crop' in sys.modules:
            del sys.modules['gemini_garment_crop']

        from .gemini_garment_crop import NODE_CLASS_MAPPINGS as GC_MAPPINGS
        from .gemini_garment_crop import NODE_DISPLAY_NAME_MAPPINGS as GC_DISPLAY

        NODE_CLASS_MAPPINGS.update(GC_MAPPINGS)
        NODE_DISPLAY_NAME_MAPPINGS.update(GC_DISPLAY)
        print(f"✅ Garment Auto Crop node loaded successfully!")
    except ImportError as e:
        print(f"⚠️  Failed to load Garment Auto Crop node: {e}")

    # Import List/Batch helpers (local — no API call)
    try:
        if 'gemini_list_batch' in sys.modules:
            del sys.modules['gemini_list_batch']

        from .gemini_list_batch import NODE_CLASS_MAPPINGS as LB_MAPPINGS
        from .gemini_list_batch import NODE_DISPLAY_NAME_MAPPINGS as LB_DISPLAY

        NODE_CLASS_MAPPINGS.update(LB_MAPPINGS)
        NODE_DISPLAY_NAME_MAPPINGS.update(LB_DISPLAY)
        print(f"✅ List/Batch helper nodes loaded successfully!")
    except ImportError as e:
        print(f"⚠️  Failed to load List/Batch helper nodes: {e}")

else:
    print("❌ Cannot load nodes due to library issues")

# Export for ComfyUI
__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']

# Print API key status (without showing the actual key)
api_key_status = "not set"
if os.getenv('GOOGLE_API_KEY'):
    key = os.getenv('GOOGLE_API_KEY')
    if key and key != 'your-api-key-here':
        api_key_status = f"found in GOOGLE_API_KEY ({len(key)} chars)"
    else:
        api_key_status = "placeholder value in GOOGLE_API_KEY - please update!"
elif os.getenv('GEMINI_API_KEY'):
    key = os.getenv('GEMINI_API_KEY')
    api_key_status = f"found in GEMINI_API_KEY ({len(key)} chars)"

print(f"🔑 API Key status: {api_key_status}")

if NODE_CLASS_MAPPINGS:
    print(f"\n✅ Gemini Nodes Suite v{__version__} ready!")
    print(f"   Loaded {len(NODE_CLASS_MAPPINGS)} node(s):")
    for node_name in NODE_DISPLAY_NAME_MAPPINGS.values():
        print(f"   • {node_name}")
    print("\n💡 Quick Guide:")
    print("   🍌 Nano Banana: Text-to-image and image editing")
    print("   🔍 Object Detection: Detect and locate objects with bounding boxes")
    print("   🎭 Segmentation: Precise object masks and segmentation")
else:
    print("\n⚠️  No nodes loaded due to errors above")
    print("   After fixing the issues, restart ComfyUI to try again")

