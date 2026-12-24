import gc
import os
import time
import torch
from pathlib import Path

from app.config import BASE_MODEL_ID, MODELS_DIR, NUNCHAKU_REPO, NUNCHAKU_RANK
from app.gpu import require_cuda, clear_cuda_cache

print("=" * 60, flush=True)
print("Testing Winning Sequence (Transformer FIRST -> Tokenizer/VAE -> Text Encoder disk-offload)", flush=True)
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

# Step 1: Nunchaku Transformer FIRST while RAM is clean
print("\n[1/4] Loading Nunchaku INT4 Transformer...", flush=True)
transformer = NunchakuQwenImageTransformer2DModel.from_pretrained(
    transformer_path,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
)
transformer.set_offload(True, use_pin_memory=False, num_blocks_on_gpu=1)
clear_cuda_cache()
print("Transformer loaded & offload set!", flush=True)

# Step 2: Tokenizer, Scheduler, VAE
print("\n[2/4] Loading Tokenizer, Scheduler, VAE...", flush=True)
tokenizer = Qwen2Tokenizer.from_pretrained(BASE_MODEL_ID, subfolder="tokenizer", local_files_only=True)
scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(BASE_MODEL_ID, subfolder="scheduler", local_files_only=True)
vae = AutoencoderKLQwenImage.from_pretrained(BASE_MODEL_ID, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True)
clear_cuda_cache()
print("Tokenizer, Scheduler, VAE loaded!", flush=True)

# Step 3: Text Encoder with 2GB RAM limit + disk offload
print("\n[3/4] Loading Qwen2.5-VL Text Encoder (2GB RAM + disk offload)...", flush=True)
text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    BASE_MODEL_ID,
    subfolder="text_encoder",
    torch_dtype=torch.bfloat16,
    local_files_only=True,
    low_cpu_mem_usage=True,
    device_map="auto",
    max_memory={"cpu": "2GiB"},
    offload_folder=str(offload_dir / "text_encoder"),
    offload_state_dict=True,
)
clear_cuda_cache()
print("Text encoder loaded!", flush=True)

# Step 4: Assembling Pipeline
print("\n[4/4] Assembling Pipeline...", flush=True)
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

print("\nPIPELINE READY! Starting image generation...", flush=True)
t0 = time.time()
with torch.inference_mode():
    res = pipe(
        prompt="A majestic lion sitting on a rock in golden savannah sunlight, 8k, photorealistic",
        negative_prompt="blurry, low quality, distorted",
        width=512,
        height=512,
        num_inference_steps=12,
        true_cfg_scale=3.5,
    )
elapsed = round(time.time() - t0, 2)
print(f"\nSUCCESS! Generation completed in {elapsed}s!", flush=True)

img = res.images[0]
out_dir = Path("outputs")
out_dir.mkdir(parents=True, exist_ok=True)
img_path = out_dir / "lion_nunchaku_test.png"
img.save(str(img_path))
print(f"Saved generated image: {img_path}", flush=True)
