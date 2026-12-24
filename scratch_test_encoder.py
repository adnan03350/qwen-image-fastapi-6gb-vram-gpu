import gc
import os
import time
import torch
from pathlib import Path
from app.config import BASE_MODEL_ID, MODELS_DIR

print("Testing text encoder device_map='cpu'...", flush=True)
from transformers import Qwen2_5_VLForConditionalGeneration

try:
    text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID,
        subfolder="text_encoder",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        low_cpu_mem_usage=True,
        device_map="cpu",
    )
    print("Success with device_map='cpu'!", flush=True)
except Exception as e:
    print("Error:", e, flush=True)
    import traceback
    traceback.print_exc()
