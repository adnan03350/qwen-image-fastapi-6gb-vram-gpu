"""
Fix for Access Violation (-1073741819):
  - Text encoder must NOT use GPU (device_map="auto" was stealing VRAM)
  - Force text encoder entirely to CPU/disk: max_memory={0: "0GiB", "cpu": "4GiB"}
  - Load transformer WITHOUT set_offload first, let it claim VRAM freely
  - Then add set_offload after if needed
"""
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import gc
import time
import torch
import psutil
from pathlib import Path

from app.config import BASE_MODEL_ID, MODELS_DIR, NUNCHAKU_REPO, NUNCHAKU_RANK
from app.gpu import require_cuda, clear_cuda_cache

def ram_gb():
    vm = psutil.virtual_memory()
    used = (vm.total - vm.available) / 1024**3
    free = vm.available / 1024**3
    return f"RAM used={used:.1f}GB free={free:.1f}GB"

def vram_gb():
    if torch.cuda.is_available():
        used = torch.cuda.memory_allocated() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        return f"VRAM used={used:.2f}GB / {total:.1f}GB"
    return "no CUDA"

print("=" * 60, flush=True)
print("Fix: Text Enc CPU-ONLY disk offload, then Transformer", flush=True)
print("=" * 60, flush=True)

gpu = require_cuda()
print(f"GPU: {gpu.device_name}  VRAM: {gpu.total_vram_gb} GB", flush=True)
print(f"Start: {ram_gb()} | {vram_gb()}\n", flush=True)

from diffusers import (
    AutoencoderKLQwenImage,
    FlowMatchEulerDiscreteScheduler,
    QwenImagePipeline,
)
from nunchaku.models.transformers.transformer_qwenimage import (
    NunchakuQwenImageTransformer2DModel,
)
from nunchaku.utils import get_precision
from transformers import Qwen2Tokenizer, Qwen2_5_VLForConditionalGeneration

precision = get_precision()
transformer_path = (
    f"{NUNCHAKU_REPO}/svdq-{precision}_r{NUNCHAKU_RANK}-qwen-image.safetensors"
)

offload_dir = MODELS_DIR / "offload" / "text_encoder"
offload_dir.mkdir(parents=True, exist_ok=True)

# Step 1: Text Encoder – CPU ONLY, no GPU at all (max_memory={0: "0GiB"})
print("[1/5] Loading Text Encoder (CPU-only disk offload) ...", flush=True)
text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    BASE_MODEL_ID,
    subfolder="text_encoder",
    torch_dtype=torch.bfloat16,
    local_files_only=True,
    low_cpu_mem_usage=True,
    device_map="auto",
    max_memory={0: "0GiB", "cpu": "4GiB"},   # <-- explicitly NO GPU
    offload_folder=str(offload_dir),
    offload_state_dict=True,
)
clear_cuda_cache()
print(f"      OK - Text Encoder | {ram_gb()} | {vram_gb()}\n", flush=True)

# Step 2: Tokenizer, Scheduler, VAE
print("[2/5] Loading Tokenizer / Scheduler / VAE ...", flush=True)
tokenizer = Qwen2Tokenizer.from_pretrained(
    BASE_MODEL_ID, subfolder="tokenizer", local_files_only=True
)
scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
    BASE_MODEL_ID, subfolder="scheduler", local_files_only=True
)
vae = AutoencoderKLQwenImage.from_pretrained(
    BASE_MODEL_ID,
    subfolder="vae",
    torch_dtype=torch.bfloat16,
    local_files_only=True,
    low_cpu_mem_usage=True,
)
clear_cuda_cache()
print(f"      OK - Tokenizer/VAE | {ram_gb()} | {vram_gb()}\n", flush=True)

# Step 3: Nunchaku Transformer – no set_offload yet, let it use VRAM
print("[3/5] Loading Nunchaku INT4 Transformer (full VRAM mode) ...", flush=True)
transformer = NunchakuQwenImageTransformer2DModel.from_pretrained(
    transformer_path,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
)
# Only add offload AFTER loading succeeds
transformer.set_offload(True, use_pin_memory=False, num_blocks_on_gpu=1)
clear_cuda_cache()
print(f"      OK - Transformer | {ram_gb()} | {vram_gb()}\n", flush=True)

# Step 4: Assemble pipeline
print("[4/5] Assembling pipeline ...", flush=True)
pipe = QwenImagePipeline(
    scheduler=scheduler,
    vae=vae,
    text_encoder=text_encoder,
    tokenizer=tokenizer,
    transformer=transformer,
)
excl = getattr(pipe, "_exclude_from_cpu_offload", [])
if "transformer" not in excl:
    excl.append("transformer")
    pipe._exclude_from_cpu_offload = excl
if hasattr(pipe.vae, "enable_tiling"):
    pipe.vae.enable_tiling()
if hasattr(pipe.vae, "enable_slicing"):
    pipe.vae.enable_slicing()
print(f"      OK - Pipeline | {ram_gb()} | {vram_gb()}\n", flush=True)

# Step 5: Generate
print("[5/5] Generating image (512x512, 12 steps) ...", flush=True)
t0 = time.time()
with torch.inference_mode():
    result = pipe(
        prompt="A majestic lion on a rock, golden hour sunlight, 8k photorealistic",
        negative_prompt="blurry, low quality, distorted",
        width=512,
        height=512,
        num_inference_steps=12,
        true_cfg_scale=3.5,
    )
elapsed = round(time.time() - t0, 2)
print(f"\nSUCCESS - Done in {elapsed}s!", flush=True)
print(f"Final: {ram_gb()} | {vram_gb()}", flush=True)

out_dir = Path("outputs")
out_dir.mkdir(parents=True, exist_ok=True)
img_path = out_dir / "test_lion.png"
result.images[0].save(str(img_path))
print(f"Saved -> {img_path}", flush=True)
