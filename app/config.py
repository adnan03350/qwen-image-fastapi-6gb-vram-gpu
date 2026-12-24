"""Application configuration for Qwen-Image local GPU generator and Mobile API."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Official Qwen-Image base model (Apache-2.0)
BASE_MODEL_ID = os.getenv("QWEN_BASE_MODEL", "Qwen/Qwen-Image")

# Nunchaku INT4 quantized transformer (Apache-2.0 derivative)
NUNCHAKU_REPO = os.getenv("NUNCHAKU_REPO", "nunchaku-tech/nunchaku-qwen-image")
NUNCHAKU_RANK = int(os.getenv("NUNCHAKU_RANK", "32"))

# Fallback INT8 Quanto model if Nunchaku is unavailable
QUANTO_MODEL_ID = os.getenv(
    "QUANTO_MODEL_ID", "ixim/Qwen-Image-2512-Quanto-INT8-Full"
)

# Hugging Face cache directory (local model cache)
HF_CACHE_DIR = os.getenv("HF_HOME", str(MODELS_DIR / "hf_cache"))
os.environ.setdefault("HF_HOME", HF_CACHE_DIR)

# Speed-tuned Inference Defaults for RTX 4050 6GB VRAM (10-15s Target)
DEFAULT_WIDTH = int(os.getenv("DEFAULT_WIDTH", "512"))
DEFAULT_HEIGHT = int(os.getenv("DEFAULT_HEIGHT", "512"))
DEFAULT_STEPS = int(os.getenv("DEFAULT_STEPS", "12"))  # 12 steps = ~10-15s on RTX 4050
DEFAULT_TRUE_CFG_SCALE = float(os.getenv("DEFAULT_TRUE_CFG_SCALE", "3.5"))
DEFAULT_NEGATIVE_PROMPT = os.getenv(
    "DEFAULT_NEGATIVE_PROMPT",
    "blurry, bad quality, low resolution, distorted anatomy, malformed limbs, extra fingers, text watermark, oversaturated",
)

# Server & Networking
HOST = os.getenv("HOST", "0.0.0.0")  # Bind to 0.0.0.0 for local network mobile device testing
PORT = int(os.getenv("PORT", "8765"))
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]

# Commercial Mobile API Settings
API_KEY = os.getenv("API_KEY", "")  # Optional API key protection; empty means open for dev
MAX_QUEUE_SIZE = int(os.getenv("MAX_QUEUE_SIZE", "10"))
ENABLE_OPENAI_API = os.getenv("ENABLE_OPENAI_API", "true").lower() in ("true", "1", "yes")

# GPU Configuration
CUDA_DEVICE_INDEX = int(os.getenv("CUDA_DEVICE_INDEX", "0"))
LOW_VRAM_THRESHOLD_GB = float(os.getenv("LOW_VRAM_THRESHOLD_GB", "8.0"))

# Curated Mobile Style Presets
STYLE_PRESETS: dict[str, dict[str, str]] = {
    "natural": {
        "name": "Natural / General",
        "prompt_prefix": "",
        "prompt_suffix": ", high quality, ultra detailed",
        "negative_prompt": "blurry, low quality, artifacts, distorted",
    },
    "photorealistic": {
        "name": "Photorealistic 8K",
        "prompt_prefix": "award winning professional photography of ",
        "prompt_suffix": ", 8k resolution, photorealistic, cinematic lighting, sharp focus, 35mm lens, f/1.8",
        "negative_prompt": "cartoon, illustration, painting, drawing, blurry, low resolution, overexposed, fake",
    },
    "anime": {
        "name": "Anime & Manga",
        "prompt_prefix": "masterpiece anime artwork, ",
        "prompt_suffix": ", vibrant colors, Makoto Shinkai style, highly detailed anime visual, studio lighting",
        "negative_prompt": "photorealistic, 3d render, photo, western comic, blurry, muted colors",
    },
    "cinematic": {
        "name": "Cinematic Movie Still",
        "prompt_prefix": "cinematic film still of ",
        "prompt_suffix": ", dramatic movie lighting, anamorphic lens flare, blockbuster color grading, 4k ultra detailed",
        "negative_prompt": "low budget, flat lighting, amateur, noisy, blurry, cartoon",
    },
    "3d_render": {
        "name": "3D Pixar / Disney Art",
        "prompt_prefix": "3D animated character render of ",
        "prompt_suffix": ", octane render, unreal engine 5, ray tracing, cute stylized, Pixar style, subsurface scattering",
        "negative_prompt": "flat 2d, sketch, photo, realistic human, low poly, noisy",
    },
    "cyberpunk": {
        "name": "Cyberpunk Sci-Fi",
        "prompt_prefix": "cyberpunk neon atmosphere, ",
        "prompt_suffix": ", glowing holographic lights, futuristic sci-fi details, rainy reflections, 8k render",
        "negative_prompt": "vintage, historical, medieval, natural, sunny daylight, low quality",
    },
    "digital_art": {
        "name": "Digital Concept Art",
        "prompt_prefix": "epic digital concept art of ",
        "prompt_suffix": ", trending on ArtStation, dynamic composition, intricate detailing, vivid color palette",
        "negative_prompt": "photo, amateur sketch, watermark, signature, blurry",
    },
    "logo_design": {
        "name": "Minimalist Logo / Icon",
        "prompt_prefix": "modern vector minimalist logo of ",
        "prompt_suffix": ", clean geometry, elegant flat design, isolated on clean background, professional branding",
        "negative_prompt": "photograph, realistic scene, messy background, text, complex gradient, clutter",
    },
}

# Mobile Resolution Presets
RESOLUTION_PRESETS: dict[str, dict[str, int]] = {
    "1:1": {"width": 512, "height": 512, "label": "Square (1:1) - Fast"},
    "9:16": {"width": 512, "height": 768, "label": "Mobile Portrait / Story (9:16)"},
    "16:9": {"width": 768, "height": 512, "label": "Landscape / Banner (16:9)"},
    "4:3": {"width": 640, "height": 480, "label": "Standard Photo (4:3)"},
    "3:4": {"width": 480, "height": 640, "label": "Portrait Photo (3:4)"},
}
