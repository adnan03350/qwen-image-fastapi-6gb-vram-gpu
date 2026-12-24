"""High-performance Qwen-Image local GPU inference engine tuned for RTX 4050 6GB VRAM."""

import base64
import gc
import io
import logging
import random
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import torch
from PIL import Image

from app.config import (
    BASE_MODEL_ID,
    CUDA_DEVICE_INDEX,
    DEFAULT_HEIGHT,
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_STEPS,
    DEFAULT_TRUE_CFG_SCALE,
    DEFAULT_WIDTH,
    LOW_VRAM_THRESHOLD_GB,
    MODELS_DIR,
    NUNCHAKU_RANK,
    NUNCHAKU_REPO,
    QUANTO_MODEL_ID,
    STYLE_PRESETS,
)
from app.gpu import (
    clear_cuda_cache,
    get_gpu_info,
    get_vram_usage_gb,
    optimize_cuda_environment,
    require_cuda,
)
from app.utils import Timer, generate_output_filename, get_output_path

logger = logging.getLogger(__name__)


@dataclass
class GenerationRequest:
    prompt: str
    negative_prompt: Optional[str] = None
    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    num_inference_steps: int = DEFAULT_STEPS
    true_cfg_scale: float = DEFAULT_TRUE_CFG_SCALE
    seed: Optional[int] = None
    style_preset: Optional[str] = None
    return_base64: bool = False
    save_to_disk: bool = True


@dataclass
class GenerationResult:
    success: bool
    image_path: Optional[str] = None
    filename: Optional[str] = None
    base64_data: Optional[str] = None
    error: Optional[str] = None
    elapsed_seconds: float = 0.0
    vram_before: dict[str, float] = field(default_factory=dict)
    vram_after: dict[str, float] = field(default_factory=dict)
    backend: str = ""
    retried: bool = False
    prompt_used: str = ""
    negative_prompt_used: str = ""
    seed_used: int = 0
    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    steps: int = DEFAULT_STEPS


def _free_memory() -> None:
    clear_cuda_cache()


class QwenImageGenerator:
    """Thread-safe, high-speed Qwen-Image generator for 6GB VRAM GPUs."""

    def __init__(self, device_index: int = CUDA_DEVICE_INDEX) -> None:
        self.device_index = device_index
        self.gpu_info = require_cuda(device_index)
        self._pipe: Any = None
        self._backend: str = ""
        self._loaded = False
        self._lock = threading.Lock()
        self._progress_callback: Optional[Callable[[int, int, int, str], None]] = None
        self._current_total_steps: int = DEFAULT_STEPS

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def set_progress_callback(
        self, callback: Optional[Callable[[int, int, int, str], None]]
    ) -> None:
        self._progress_callback = callback

    def _report_progress(self, step: int, total: int, message: str) -> None:
        percent = int((step / max(1, total)) * 100) if total > 0 else 0
        if self._progress_callback:
            try:
                self._progress_callback(step, total, percent, message)
            except Exception as e:
                logger.debug("Progress callback error: %s", e)
        logger.info("[%d%%] %s (%d/%d)", percent, message, step, total)

    def load(self) -> None:
        """Load the pipeline once during startup (Nunchaku INT4 preferred)."""
        with self._lock:
            if self._loaded:
                return

            optimize_cuda_environment()
            self._report_progress(0, 5, "Initializing CUDA and loading Qwen-Image engine")

            if self._try_load_nunchaku():
                self._loaded = True
                return

            logger.warning("Nunchaku INT4 not available; falling back to Quanto INT8.")
            self._load_quanto_int8()
            self._loaded = True

    def _try_load_nunchaku(self) -> bool:
        try:
            from diffusers import (
                AutoencoderKLQwenImage,
                FlowMatchEulerDiscreteScheduler,
                QwenImagePipeline,
            )
            from nunchaku.models.transformers.transformer_qwenimage import (
                NunchakuQwenImageTransformer2DModel,
            )
            from nunchaku.utils import get_precision
            from transformers import Qwen2Tokenizer
        except ImportError as e:
            logger.warning("Nunchaku or Diffusers import error: %s", e)
            return False

        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as TextEncoderCls
        except ImportError:
            from transformers import AutoModel as TextEncoderCls

        precision = get_precision()
        transformer_path = (
            f"{NUNCHAKU_REPO}/svdq-{precision}_r{NUNCHAKU_RANK}-qwen-image.safetensors"
        )
        offload_dir = MODELS_DIR / "offload"
        offload_dir.mkdir(parents=True, exist_ok=True)

        # Stage 1: Load Nunchaku INT4 Transformer FIRST (while RAM commit charge is fresh)
        self._report_progress(1, 5, f"Loading Nunchaku INT4 Transformer ({precision})")
        transformer = NunchakuQwenImageTransformer2DModel.from_pretrained(
            transformer_path,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        # Configure block streaming for 6GB VRAM
        num_blocks = 1 if self.gpu_info.total_vram_gb <= 6.5 else 2
        transformer.set_offload(
            True,
            use_pin_memory=False,
            num_blocks_on_gpu=num_blocks,
        )
        _free_memory()

        # Stage 2: Tokenizer, Scheduler, and VAE
        self._report_progress(2, 5, "Loading Tokenizer, Scheduler, and VAE")
        tokenizer = Qwen2Tokenizer.from_pretrained(
            BASE_MODEL_ID,
            subfolder="tokenizer",
            local_files_only=True,
        )
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            BASE_MODEL_ID,
            subfolder="scheduler",
            local_files_only=True,
        )
        vae = AutoencoderKLQwenImage.from_pretrained(
            BASE_MODEL_ID,
            subfolder="vae",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        _free_memory()

        # Stage 3: Text Encoder (Qwen2.5-VL)
        self._report_progress(3, 5, "Loading Qwen2.5-VL Text Encoder")
        text_encoder = self._load_text_encoder(TextEncoderCls, offload_dir)
        _free_memory()

        # Stage 4: Assemble Pipeline
        self._report_progress(4, 5, "Assembling GPU Pipeline & VAE Optimizations")
        pipe = QwenImagePipeline(
            scheduler=scheduler,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            transformer=transformer,
        )

        self._apply_memory_optimizations(
            pipe, transformer=transformer, use_nunchaku=True
        )

        self._pipe = pipe
        self._backend = f"nunchaku-int4-{precision}-r{NUNCHAKU_RANK}"
        self._report_progress(5, 5, f"Qwen-Image Engine Ready ({self._backend})")
        return True

    def _load_text_encoder(self, text_encoder_cls: Any, offload_dir: Path) -> Any:
        """Load text encoder safely for 16GB system RAM."""
        common_kwargs = {
            "subfolder": "text_encoder",
            "torch_dtype": torch.bfloat16,
            "local_files_only": True,
            "low_cpu_mem_usage": True,
        }

        try:
            logger.info("Loading text encoder on CPU...")
            return text_encoder_cls.from_pretrained(
                BASE_MODEL_ID,
                device_map="cpu",
                **common_kwargs,
            )
        except Exception as exc:
            logger.warning("CPU device_map failed (%s); trying disk offload.", exc)

        _free_memory()
        return text_encoder_cls.from_pretrained(
            BASE_MODEL_ID,
            device_map="auto",
            offload_folder=str(offload_dir / "text_encoder"),
            offload_state_dict=True,
            **common_kwargs,
        )

    def _load_quanto_int8(self) -> None:
        from diffusers import DiffusionPipeline

        self._report_progress(1, 3, f"Loading Quanto INT8 model: {QUANTO_MODEL_ID}")
        pipe = DiffusionPipeline.from_pretrained(
            QUANTO_MODEL_ID,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            local_files_only=False,
        )
        self._apply_memory_optimizations(pipe, use_nunchaku=False)
        self._pipe = pipe
        self._backend = "quanto-int8"
        self._report_progress(3, 3, f"Model Ready ({self._backend})")

    def _apply_memory_optimizations(
        self,
        pipe: Any,
        transformer: Any = None,
        use_nunchaku: bool = False,
    ) -> None:
        """Apply high-speed VRAM optimizations for 6GB VRAM."""
        gpu_mem_gb = self.gpu_info.total_vram_gb
        low_vram = gpu_mem_gb < LOW_VRAM_THRESHOLD_GB

        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()

        if hasattr(pipe, "vae") and pipe.vae is not None:
            if hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            if hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()
            try:
                pipe.vae.to("cpu")
            except Exception as exc:
                logger.debug("Could not move VAE to CPU: %s", exc)

        if use_nunchaku and transformer is not None and low_vram:
            if "transformer" not in getattr(pipe, "_exclude_from_cpu_offload", []):
                pipe._exclude_from_cpu_offload.append("transformer")
            logger.info("Low-VRAM Nunchaku streaming setup active")
        elif low_vram:
            try:
                pipe.enable_model_cpu_offload(gpu_id=self.device_index)
            except Exception as exc:
                logger.warning("model_cpu_offload: %s", exc)
        else:
            pipe.to(f"cuda:{self.device_index}")

        _free_memory()

    def _prepare_prompts(
        self, prompt: str, negative_prompt: Optional[str], style_preset: Optional[str]
    ) -> tuple[str, str]:
        """Apply preset styling and clean prompts."""
        final_prompt = prompt.strip()
        final_negative = (
            negative_prompt.strip()
            if negative_prompt and negative_prompt.strip()
            else DEFAULT_NEGATIVE_PROMPT
        )

        if style_preset and style_preset in STYLE_PRESETS:
            preset = STYLE_PRESETS[style_preset]
            prefix = preset.get("prompt_prefix", "")
            suffix = preset.get("prompt_suffix", "")
            preset_negative = preset.get("negative_prompt", "")

            if prefix and not final_prompt.lower().startswith(prefix.lower()):
                final_prompt = f"{prefix}{final_prompt}"
            if suffix and not final_prompt.lower().endswith(suffix.lower()):
                final_prompt = f"{final_prompt}{suffix}"
            if preset_negative:
                final_negative = f"{final_negative}, {preset_negative}".strip(", ")

        return final_prompt, final_negative

    def _callback_on_step_end(
        self, pipe: Any, step: int, timestep: int, kwargs: dict
    ) -> dict:
        step_no = step + 1
        self._report_progress(
            step_no,
            self._current_total_steps,
            f"Generating image (Denoising step {step_no}/{self._current_total_steps})",
        )
        return kwargs

    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Generate an image with hardware acceleration and thread safety."""
        if not self._loaded:
            self.load()

        with self._lock:
            timer = Timer()
            vram_before = get_vram_usage_gb(self.device_index)

            try:
                with torch.inference_mode():
                    return self._run_generation(
                        request, timer, vram_before, retried=False
                    )
            except torch.cuda.OutOfMemoryError as oom:
                clear_cuda_cache()
                logger.error("CUDA OOM encountered: %s", oom)
                return self._retry_after_oom(request, timer, vram_before, str(oom))
            except Exception as exc:
                logger.exception("Inference error: %s", exc)
                return GenerationResult(
                    success=False,
                    error=f"Generation failed: {exc}",
                    elapsed_seconds=timer.elapsed_seconds(),
                    vram_before=vram_before,
                    vram_after=get_vram_usage_gb(self.device_index),
                    backend=self._backend,
                )

    def _run_generation(
        self,
        request: GenerationRequest,
        timer: Timer,
        vram_before: dict[str, float],
        retried: bool,
    ) -> GenerationResult:
        final_prompt, final_negative = self._prepare_prompts(
            request.prompt, request.negative_prompt, request.style_preset
        )

        seed = request.seed if request.seed is not None else random.randint(1, 2147483647)
        generator = torch.Generator(device=f"cuda:{self.device_index}").manual_seed(seed)
        self._current_total_steps = request.num_inference_steps

        self._report_progress(0, self._current_total_steps, "Encoding text prompt...")

        pipe_kwargs: dict[str, Any] = {
            "prompt": final_prompt,
            "negative_prompt": final_negative,
            "width": request.width,
            "height": request.height,
            "num_inference_steps": request.num_inference_steps,
            "true_cfg_scale": request.true_cfg_scale,
            "generator": generator,
            "callback_on_step_end": self._callback_on_step_end,
            "callback_on_step_end_tensor_inputs": ["latents"],
        }

        # Run model inference
        result = self._pipe(**pipe_kwargs)
        image: Image.Image = result.images[0]

        # Save to disk
        filename = generate_output_filename()
        output_path = get_output_path(filename)
        if request.save_to_disk:
            image.save(str(output_path), format="PNG", optimize=True)

        # Encode Base64 if requested for mobile app
        base64_str: Optional[str] = None
        if request.return_base64:
            buffer = io.BytesIO()
            image.save(buffer, format="PNG", optimize=True)
            base64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")

        _free_memory()
        vram_after = get_vram_usage_gb(self.device_index)
        elapsed = timer.elapsed_seconds()

        self._report_progress(
            self._current_total_steps,
            self._current_total_steps,
            f"Image completed in {elapsed}s",
        )

        return GenerationResult(
            success=True,
            image_path=str(output_path) if request.save_to_disk else None,
            filename=filename if request.save_to_disk else None,
            base64_data=base64_str,
            elapsed_seconds=elapsed,
            vram_before=vram_before,
            vram_after=vram_after,
            backend=self._backend,
            retried=retried,
            prompt_used=final_prompt,
            negative_prompt_used=final_negative,
            seed_used=seed,
            width=request.width,
            height=request.height,
            steps=request.num_inference_steps,
        )

    def _retry_after_oom(
        self,
        request: GenerationRequest,
        timer: Timer,
        vram_before: dict[str, float],
        oom_message: str,
    ) -> GenerationResult:
        """Auto-recovery with optimized resolution for 6GB VRAM."""
        clear_cuda_cache()

        reduced = GenerationRequest(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            width=min(request.width, 512),
            height=min(request.height, 512),
            num_inference_steps=min(request.num_inference_steps, 12),
            true_cfg_scale=request.true_cfg_scale,
            seed=request.seed,
            style_preset=request.style_preset,
            return_base64=request.return_base64,
            save_to_disk=request.save_to_disk,
        )

        if (
            reduced.width == request.width
            and reduced.height == request.height
            and reduced.num_inference_steps == request.num_inference_steps
        ):
            return GenerationResult(
                success=False,
                error=(
                    f"CUDA Out of Memory: {oom_message}. "
                    "Please close background GPU apps and try again."
                ),
                elapsed_seconds=timer.elapsed_seconds(),
                vram_before=vram_before,
                vram_after=get_vram_usage_gb(self.device_index),
                backend=self._backend,
                retried=True,
            )

        logger.info(
            "Auto-retrying with safe settings: %dx%d, %d steps",
            reduced.width,
            reduced.height,
            reduced.num_inference_steps,
        )

        try:
            with torch.inference_mode():
                return self._run_generation(reduced, timer, vram_before, retried=True)
        except Exception as exc:
            clear_cuda_cache()
            return GenerationResult(
                success=False,
                error=f"Recovery failed: {exc}",
                elapsed_seconds=timer.elapsed_seconds(),
                vram_before=vram_before,
                vram_after=get_vram_usage_gb(self.device_index),
                backend=self._backend,
                retried=True,
            )

    def verify_cuda_inference(self) -> dict[str, Any]:
        """Verify pipeline configuration on CUDA."""
        info = get_gpu_info(self.device_index)
        return {
            "cuda_available": info.available,
            "device": info.device,
            "gpu_name": info.device_name,
            "compute_capability": info.compute_capability,
            "backend": self._backend,
            "pipeline_loaded": self._loaded,
            "tf32_enabled": info.tf32_enabled,
            "cudnn_benchmark": info.cudnn_benchmark,
        }


_generator: Optional[QwenImageGenerator] = None


def get_generator() -> QwenImageGenerator:
    global _generator
    if _generator is None:
        _generator = QwenImageGenerator()
    return _generator
