import gc
import os
import time
import torch
from pathlib import Path

from app.config import BASE_MODEL_ID, MODELS_DIR, NUNCHAKU_REPO, NUNCHAKU_RANK
from app.gpu import require_cuda, clear_cuda_cache

print("=" * 60, flush=True)
print("Testing Complete Pipeline: Nunchaku INT4 + CPU Text Encoder", flush=True)
print("=" * 60, flush=True)

gpu = require_cuda()
print(f"GPU: {gpu.device_name} | VRAM: {gpu.total_vram_gb} GB", flush=True)

from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler, QwenImagePipeline
from nunchaku.models.transformers.transformer_qwenimage import NunchakuQwenImageTransformer2DModel
from nunchaku.utils import get_precision
from transformers import Qwen2Tokenizer, Qwen2_5_VLForConditionalGeneration

precision = get_precision()
transformer_path = f"{NUNCHAKU_REPO}/svdq-{precision}_r{NUNCHAKU_RANK}-qwen-image.safetensors"

# Step 1: Transformer
print("\n[1/4] Loading Nunchaku INT4 Transformer...", flush=True)
transformer = NunchakuQwenImageTransformer2DModel.from_pretrained(
    transformer_path,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
)
transformer.set_offload(True, use_pin_memory=False, num_blocks_on_gpu=1)
clear_cuda_cache()
print("Transformer ready!", flush=True)

# Step 2: Tokenizer, Scheduler, VAE
print("\n[2/4] Loading Tokenizer, Scheduler, VAE...", flush=True)
tokenizer = Qwen2Tokenizer.from_pretrained(BASE_MODEL_ID, subfolder="tokenizer", local_files_only=True)
scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(BASE_MODEL_ID, subfolder="scheduler", local_files_only=True)
vae = AutoencoderKLQwenImage.from_pretrained(BASE_MODEL_ID, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True)
clear_cuda_cache()
print("Tokenizer, Scheduler, VAE ready!", flush=True)

# Step 3: Text Encoder on CPU
print("\n[3/4] Loading Text Encoder on CPU...", flush=True)
text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    BASE_MODEL_ID,
    subfolder="text_encoder",
    torch_dtype=torch.bfloat16,
    local_files_only=True,
    low_cpu_mem_usage=True,
    device_map="cpu",
)
clear_cuda_cache()
print("Text Encoder ready!", flush=True)

# Step 4: Pipeline Assembly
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

print("\nModel pipeline loaded successfully! Running test inference...", flush=True)
t0 = time.time()
with torch.inference_mode():
    res = pipe(
        prompt="A serene mountain lake at sunrise, highly detailed",
        negative_prompt="blurry, low quality",
        width=512,
        height=512,
        num_inference_steps=12,
        true_cfg_scale=3.5,
    )
elapsed = round(time.time() - t0, 2)
print(f"\nSUCCESS! Generation completed in {elapsed} seconds!", flush=True)
img = res.images[0]
out_file = Path("outputs") / "test_nunchaku_success.png"
img.save(str(out_file))
print(f"Saved image to: {out_file}", flush=True)
