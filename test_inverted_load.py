import gc
import os
import time
import torch
from pathlib import Path

from app.config import BASE_MODEL_ID, MODELS_DIR, NUNCHAKU_REPO, NUNCHAKU_RANK
from app.gpu import require_cuda, clear_cuda_cache

print("=" * 60, flush=True)
print("Testing Inverted Loading Order (Transformer -> VAE -> Text Encoder)", flush=True)
print("=" * 60, flush=True)

gpu = require_cuda()
print(f"GPU: {gpu.device_name} | VRAM: {gpu.total_vram_gb} GB", flush=True)

from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, QwenImagePipeline
from nunchaku.models.transformers.transformer_qwenimage import NunchakuQwenImageTransformer2DModel
from nunchaku.utils import get_precision
from transformers import Qwen2Tokenizer, Qwen2_5_VLForConditionalGeneration

precision = get_precision()
transformer_path = f"{NUNCHAKU_REPO}/svdq-{precision}_r{NUNCHAKU_RANK}-qwen-image.safetensors"
offload_dir = MODELS_DIR / "offload"
offload_dir.mkdir(parents=True, exist_ok=True)

# Step 1: Tokenizer & Scheduler & VAE
print("\n[1/4] Loading Tokenizer, Scheduler, VAE...", flush=True)
tokenizer = Qwen2Tokenizer.from_pretrained(BASE_MODEL_ID, subfolder="tokenizer", local_files_only=True)
scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(BASE_MODEL_ID, subfolder="scheduler", local_files_only=True)
vae = AutoencoderKLQwenImage.from_pretrained(BASE_MODEL_ID, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True)
clear_cuda_cache()

# Step 2: Transformer FIRST (while RAM is fresh and commit charge is lowest)
print("\n[2/4] Loading Nunchaku INT4 Transformer...", flush=True)
transformer = NunchakuQwenImageTransformer2DModel.from_pretrained(
    transformer_path,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
)
print("Setting transformer offload (1 block on GPU)...", flush=True)
transformer.set_offload(True, use_pin_memory=False, num_blocks_on_gpu=1)
clear_cuda_cache()
print("Transformer loaded and offload configured!", flush=True)

# Step 3: Text Encoder
print("\n[3/4] Loading Qwen2.5-VL Text Encoder with disk offload...", flush=True)
text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    BASE_MODEL_ID,
    subfolder="text_encoder",
    torch_dtype=torch.bfloat16,
    local_files_only=True,
    low_cpu_mem_usage=True,
    device_map="auto",
    max_memory={0: "1GiB", "cpu": "4GiB"},
    offload_folder=str(offload_dir / "text_encoder"),
    offload_state_dict=True,
)
clear_cuda_cache()
print("Text encoder loaded!", flush=True)

# Step 4: Assembling Pipeline
print("\n[4/4] Assembling QwenImagePipeline...", flush=True)
pipe = QwenImagePipeline(
    scheduler=scheduler,
    vae=vae,
    text_encoder=text_encoder,
    tokenizer=tokenizer,
    transformer=transformer,
)
if "transformer" not in getattr(pipe, "_exclude_from_cpu_offload", []):
    pipe._exclude_from_cpu_offload.append("transformer")
if hasattr(pipe.vae, "enable_tiling"):
    pipe.vae.enable_tiling()
if hasattr(pipe.vae, "enable_slicing"):
    pipe.vae.enable_slicing()

print("\nPIPELINE READY ON CUDA!", flush=True)
