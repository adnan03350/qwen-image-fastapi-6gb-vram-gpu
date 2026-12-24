"""Single image generation test with execution timing."""

import time
import torch
from app.generator import GenerationRequest, get_generator
from app.gpu import get_gpu_info, get_vram_usage_gb

def test_single_generation():
    print("=" * 60)
    print("Testing Qwen-Image Single Image Generation on Local GPU")
    print("=" * 60)
    
    gpu = get_gpu_info()
    print(f"GPU: {gpu.device_name} | Total VRAM: {gpu.total_vram_gb} GB")
    
    gen = get_generator()
    print("Loading model pipeline into GPU memory...")
    start_load = time.time()
    gen.load()
    print(f"Model loaded in {round(time.time() - start_load, 2)}s | Backend: {gen.backend}")
    
    print("\nStarting generation test...")
    req = GenerationRequest(
        prompt="A cute fluffy red panda sitting on a tree branch, vibrant autumn leaves, 8k resolution, photorealistic",
        style_preset="photorealistic",
        width=512,
        height=512,
        num_inference_steps=12,
        true_cfg_scale=3.5,
        seed=42,
        return_base64=False,
        save_to_disk=True,
    )
    
    t0 = time.time()
    result = gen.generate(req)
    t1 = time.time()
    
    print("\n" + "=" * 60)
    print("Generation Result:")
    print("=" * 60)
    print(f"Success: {result.success}")
    if result.success:
        print(f"Image Saved: {result.image_path}")
        print(f"Filename: {result.filename}")
        print(f"Generation Time: {result.elapsed_seconds} seconds (Wall clock: {round(t1 - t0, 2)}s)")
        print(f"Seed Used: {result.seed_used}")
        print(f"VRAM After: {result.vram_after.get('allocated_gb', 0)} GB allocated / {result.vram_after.get('total_gb', 0)} GB total")
    else:
        print(f"Error: {result.error}")
    print("=" * 60)

if __name__ == "__main__":
    test_single_generation()
