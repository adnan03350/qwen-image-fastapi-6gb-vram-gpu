import gc
import os
import torch
from pathlib import Path
from app.config import BASE_MODEL_ID, MODELS_DIR

offload_dir = MODELS_DIR / "offload" / "text_encoder"
offload_dir.mkdir(parents=True, exist_ok=True)

print("Testing text encoder with low RAM max_memory disk offload...", flush=True)
from transformers import Qwen2_5_VLForConditionalGeneration

text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    BASE_MODEL_ID,
    subfolder="text_encoder",
    torch_dtype=torch.bfloat16,
    local_files_only=True,
    low_cpu_mem_usage=True,
    device_map="auto",
    max_memory={"cpu": "2GiB"},
    offload_folder=str(offload_dir),
    offload_state_dict=True,
)
print("SUCCESS: Text encoder loaded with 2GiB RAM limit and disk offload!", flush=True)
