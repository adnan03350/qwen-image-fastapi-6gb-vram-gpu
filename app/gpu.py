"""NVIDIA CUDA GPU detection, optimization, and diagnostics for RTX 4050 / Ada Lovelace."""

import gc
import logging
from dataclasses import asdict, dataclass
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)


@dataclass
class GPUInfo:
    available: bool
    device_index: int
    device_name: str
    total_vram_gb: float
    cuda_version: str
    torch_cuda_version: str
    compute_capability: str
    device: str
    tf32_enabled: bool = True
    cudnn_benchmark: bool = True

    def summary_lines(self) -> list[str]:
        if not self.available:
            return [
                "CUDA Available: False",
                "No NVIDIA CUDA GPU detected.",
            ]
        return [
            "CUDA Available: True",
            f"GPU: {self.device_name} (Compute Capability: {self.compute_capability})",
            f"VRAM: approximately {self.total_vram_gb:.1f} GB GDDR6",
            f"Device: cuda:{self.device_index}",
            f"CUDA Version: {self.cuda_version} | PyTorch: {torch.__version__}",
            "Speed Optimization: cuDNN Benchmark & TF32 Enabled",
        ]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def optimize_cuda_environment() -> None:
    """Enable CUDA performance flags for fast inference on RTX 4050."""
    if torch.cuda.is_available():
        # Allow TensorFloat-32 for faster matrix multiplications on Ampere/Ada Lovelace
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Enable cuDNN auto-tuner for convolution / attention speed
        torch.backends.cudnn.benchmark = True
        logger.info("CUDA optimizations (TF32 + cuDNN benchmark) enabled")


def get_gpu_info(device_index: int = 0) -> GPUInfo:
    """Detect CUDA availability and return GPU diagnostics."""
    available = torch.cuda.is_available()

    if not available:
        return GPUInfo(
            available=False,
            device_index=device_index,
            device_name="N/A",
            total_vram_gb=0.0,
            cuda_version="N/A",
            torch_cuda_version=torch.version.cuda or "N/A",
            compute_capability="N/A",
            device="cpu",
            tf32_enabled=False,
            cudnn_benchmark=False,
        )

    props = torch.cuda.get_device_properties(device_index)
    total_gb = props.total_memory / (1024 ** 3)
    compute_cap = f"{props.major}.{props.minor}"

    return GPUInfo(
        available=True,
        device_index=device_index,
        device_name=props.name,
        total_vram_gb=round(total_gb, 2),
        cuda_version=torch.version.cuda or "N/A",
        torch_cuda_version=torch.version.cuda or "N/A",
        compute_capability=compute_cap,
        device=f"cuda:{device_index}",
        tf32_enabled=torch.backends.cuda.matmul.allow_tf32,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
    )


def require_cuda(device_index: int = 0) -> GPUInfo:
    """Require NVIDIA CUDA; raise if unavailable."""
    info = get_gpu_info(device_index)
    if not info.available:
        raise RuntimeError(
            "NVIDIA CUDA is required for local GPU inference. "
            "Install PyTorch with CUDA support and ensure an NVIDIA GPU is available."
        )
    optimize_cuda_environment()
    return info


def get_vram_usage_gb(device_index: int = 0) -> dict[str, float]:
    """Return current GPU memory usage in GB."""
    if not torch.cuda.is_available():
        return {
            "allocated_gb": 0.0,
            "reserved_gb": 0.0,
            "free_gb": 0.0,
            "total_gb": 0.0,
        }

    allocated = torch.cuda.memory_allocated(device_index) / (1024 ** 3)
    reserved = torch.cuda.memory_reserved(device_index) / (1024 ** 3)
    total = torch.cuda.get_device_properties(device_index).total_memory / (1024 ** 3)
    free = max(0.0, total - allocated)

    return {
        "allocated_gb": round(allocated, 3),
        "reserved_gb": round(reserved, 3),
        "free_gb": round(free, 3),
        "total_gb": round(total, 2),
    }


def clear_cuda_cache() -> None:
    """Clear PyTorch CUDA cache and run garbage collection."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
