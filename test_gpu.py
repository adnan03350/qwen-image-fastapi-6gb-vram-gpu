"""Verify NVIDIA CUDA and PyTorch GPU access."""

import sys

import torch


def main() -> int:
    print("=" * 50)
    print("GPU Verification Test")
    print("=" * 50)
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("\nERROR: CUDA is not available.")
        print("Install PyTorch with CUDA: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124")
        return 1

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2)
    print(f"VRAM: {vram_gb} GB")
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"Device: cuda:0")

    # Small CUDA tensor operation
    print("\nRunning CUDA tensor test...")
    try:
        a = torch.randn(1024, 1024, device="cuda:0")
        b = torch.randn(1024, 1024, device="cuda:0")
        c = torch.matmul(a, b)
        torch.cuda.synchronize()
        print(f"CUDA tensor operation OK (result shape: {c.shape}, device: {c.device})")
    except Exception as exc:
        print(f"ERROR: CUDA tensor operation failed: {exc}")
        return 1

    print("\nAll GPU checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
