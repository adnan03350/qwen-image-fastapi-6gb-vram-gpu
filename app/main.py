"""FastAPI Application for Local Qwen-Image GPU Generation & Commercial Mobile Integration."""

import asyncio
import json
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Query,
    Request,
    Security,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.security.api_key import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import (
    API_KEY,
    CORS_ORIGINS,
    DEFAULT_HEIGHT,
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_STEPS,
    DEFAULT_TRUE_CFG_SCALE,
    DEFAULT_WIDTH,
    ENABLE_OPENAI_API,
    HOST,
    MAX_QUEUE_SIZE,
    OUTPUTS_DIR,
    PORT,
    RESOLUTION_PRESETS,
    STYLE_PRESETS,
)
from app.generator import GenerationRequest, GenerationResult, get_generator
from app.gpu import get_gpu_info, get_vram_usage_gb, require_cuda

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("qwen_api")

# Async Job Queue & Real-time Stream State
_jobs_lock = threading.Lock()
_jobs_db: Dict[str, Dict[str, Any]] = {}

_stream_subscribers: List[asyncio.Queue] = []
_stream_lock = threading.Lock()

api_key_header_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(
    api_key_header: Optional[str] = Security(api_key_header_scheme),
    authorization: Optional[str] = Header(None),
) -> bool:
    """Validate API Key if API_KEY is set in environment."""
    if not API_KEY:
        return True  # Dev mode: open

    # Check X-API-Key
    if api_key_header and api_key_header == API_KEY:
        return True

    # Check Authorization: Bearer <API_KEY>
    if authorization:
        parts = authorization.split()
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1] == API_KEY:
            return True

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing API key. Pass 'X-API-Key' header or 'Authorization: Bearer <key>'.",
    )


def _broadcast_progress(step: int, total: int, percent: int, message: str) -> None:
    """Thread-safe progress notifier for streaming clients."""
    payload = {
        "event": "progress",
        "step": step,
        "total": total,
        "percent": percent,
        "message": message,
        "timestamp": time.time(),
    }
    data_str = f"data: {json.dumps(payload)}\n\n"

    with _stream_lock:
        dead_queues = []
        for q in _stream_subscribers:
            try:
                q.put_nowait(data_str)
            except Exception:
                dead_queues.append(q)
        for dq in dead_queues:
            _stream_subscribers.remove(dq)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: initialize CUDA environment and load model."""
    print("=" * 60)
    print("  Qwen-Image Local GPU Generator - Commercial Mobile API")
    print("=" * 60)

    try:
        gpu = require_cuda()
        for line in gpu.summary_lines():
            print(f"  {line}")
        print("=" * 60)
        print("Pre-warming Qwen-Image model into GPU memory...")

        gen = get_generator()
        gen.set_progress_callback(_broadcast_progress)
        gen.load()

        verify = gen.verify_cuda_inference()
        logger.info("CUDA Verification: %s", verify)
        print("Engine is ONLINE and ready for inference.")
        print(f"Swagger API Docs: http://127.0.0.1:{PORT}/docs")
        print(f"Web Dashboard:    http://127.0.0.1:{PORT}")
        print("=" * 60)
    except Exception as exc:
        logger.error("Startup error: %s", exc)
        print(f"ERROR on startup: {exc}")

    yield
    print("Shutting down Qwen-Image server.")


# FastAPI Application instance
app = FastAPI(
    title="Qwen-Image Mobile API",
    description="High-Speed Local Qwen-Image GPU Generation Backend for Mobile & Web Applications.",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS Configuration for Flutter, React Native, Swift, Kotlin & Web
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve generated images statically
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


# ==========================================
# Request & Response Models
# ==========================================


class GenerateImageRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Text description of the image to generate.",
        example="A futuristic cyberpunk city with neon reflections in rain, 8k",
    )
    negative_prompt: Optional[str] = Field(
        default=None,
        description="Elements to exclude from the image.",
    )
    width: int = Field(
        DEFAULT_WIDTH,
        ge=256,
        le=1536,
        description="Image width in pixels (multiples of 8).",
        example=512,
    )
    height: int = Field(
        DEFAULT_HEIGHT,
        ge=256,
        le=1536,
        description="Image height in pixels (multiples of 8).",
        example=512,
    )
    num_inference_steps: int = Field(
        DEFAULT_STEPS,
        ge=4,
        le=50,
        description="Number of denoising steps (12 steps = ~10-15s speed).",
        example=12,
    )
    true_cfg_scale: float = Field(
        DEFAULT_TRUE_CFG_SCALE,
        ge=1.0,
        le=15.0,
        description="Guidance scale.",
        example=3.5,
    )
    seed: Optional[int] = Field(
        default=None,
        description="Random seed for reproducibility.",
    )
    style_preset: Optional[str] = Field(
        default=None,
        description="Optional style preset: 'photorealistic', 'anime', 'cinematic', '3d_render', 'cyberpunk', 'digital_art', 'logo_design'.",
        example="photorealistic",
    )
    response_format: str = Field(
        "url",
        pattern="^(url|b64_json|both)$",
        description="Format of the returned image: 'url', 'b64_json', or 'both'.",
    )


class GenerateImageResponse(BaseModel):
    success: bool
    job_id: Optional[str] = None
    filename: Optional[str] = None
    image_url: Optional[str] = None
    b64_json: Optional[str] = None
    elapsed_seconds: float = 0.0
    prompt_used: str = ""
    negative_prompt_used: str = ""
    seed: int = 0
    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    steps: int = DEFAULT_STEPS
    backend: str = ""
    retried: bool = False
    error: Optional[str] = None


class OpenAIImageItem(BaseModel):
    url: Optional[str] = None
    b64_json: Optional[str] = None
    revised_prompt: Optional[str] = None


class OpenAIImagesResponse(BaseModel):
    created: int
    data: List[OpenAIImageItem]


class OpenAIGenerationRequest(BaseModel):
    prompt: str
    model: Optional[str] = "qwen-image"
    n: Optional[int] = 1
    quality: Optional[str] = "standard"
    response_format: Optional[str] = "url"
    size: Optional[str] = "512x512"
    style: Optional[str] = None


# ==========================================
# Core API Routes
# ==========================================


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index():
    """Web Tester Dashboard."""
    html_path = Path(__file__).parent / "static" / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/api/v1/health", tags=["System"])
async def health_check():
    """Health check endpoint for mobile load balancers & monitoring."""
    gen = get_generator()
    gpu = get_gpu_info()
    return {
        "status": "healthy" if gen.is_loaded else "loading",
        "model_loaded": gen.is_loaded,
        "backend": gen.backend,
        "gpu_available": gpu.available,
        "vram_free_gb": get_vram_usage_gb().get("free_gb", 0.0),
        "timestamp": time.time(),
    }


@app.get("/api/v1/gpu", tags=["System"])
async def gpu_diagnostics():
    """Detailed GPU hardware and VRAM telemetry."""
    gpu = get_gpu_info()
    vram = get_vram_usage_gb()
    gen = get_generator()
    return {
        "gpu": gpu.to_dict(),
        "vram": vram,
        "backend": gen.backend,
        "pipeline_loaded": gen.is_loaded,
    }


@app.get("/api/v1/presets", tags=["Presets"])
async def list_presets():
    """Return all available style presets and mobile resolutions."""
    return {
        "styles": STYLE_PRESETS,
        "resolutions": RESOLUTION_PRESETS,
    }


@app.post(
    "/api/v1/generate",
    response_model=GenerateImageResponse,
    tags=["Generation"],
    dependencies=[Depends(verify_api_key)],
)
async def generate_image(request: Request, body: GenerateImageRequest):
    """
    Synchronous High-Speed Generation:
    Generates an image directly and returns the URL and/or Base64 data in 10-15s.
    """
    gen = get_generator()
    if not gen.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is still initializing in GPU memory. Please retry in a few seconds.",
        )

    return_base64 = body.response_format in ("b64_json", "both")

    req = GenerationRequest(
        prompt=body.prompt,
        negative_prompt=body.negative_prompt,
        width=body.width,
        height=body.height,
        num_inference_steps=body.num_inference_steps,
        true_cfg_scale=body.true_cfg_scale,
        seed=body.seed,
        style_preset=body.style_preset,
        return_base64=return_base64,
        save_to_disk=True,
    )

    # Run generation in thread pool
    loop = asyncio.get_running_loop()
    result: GenerationResult = await loop.run_in_executor(None, gen.generate, req)

    if not result.success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=result.error or "Generation failed on GPU.",
        )

    base_url = str(request.base_url).rstrip("/")
    image_url = f"{base_url}/outputs/{result.filename}" if result.filename else None

    return GenerateImageResponse(
        success=True,
        filename=result.filename,
        image_url=image_url if body.response_format in ("url", "both") else None,
        b64_json=result.base64_data if return_base64 else None,
        elapsed_seconds=result.elapsed_seconds,
        prompt_used=result.prompt_used,
        negative_prompt_used=result.negative_prompt_used,
        seed=result.seed_used,
        width=result.width,
        height=result.height,
        steps=result.steps,
        backend=result.backend,
        retried=result.retried,
    )


@app.get("/api/v1/generate/stream", tags=["Streaming"])
async def stream_generation_progress():
    """
    Server-Sent Events (SSE) stream for live mobile progress bars.
    Mobile app connects to this stream and receives real-time step percentage updates.
    """
    async def event_generator() -> AsyncGenerator[str, None]:
        q: asyncio.Queue = asyncio.Queue()
        with _stream_lock:
            _stream_subscribers.append(q)

        try:
            yield "data: {\"event\": \"connected\", \"message\": \"SSE stream active\"}\n\n"
            while True:
                data = await q.get()
                yield data
        except asyncio.CancelledError:
            pass
        finally:
            with _stream_lock:
                if q in _stream_subscribers:
                    _stream_subscribers.remove(q)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post(
    "/api/v1/generate/async",
    tags=["Async Queue"],
    dependencies=[Depends(verify_api_key)],
)
async def generate_image_async(
    request: Request,
    body: GenerateImageRequest,
    background_tasks: BackgroundTasks,
):
    """
    Asynchronous Generation Queue:
    Queues the image generation task and returns a `job_id` immediately.
    """
    with _jobs_lock:
        if len(_jobs_db) >= MAX_QUEUE_SIZE:
            # Clean up finished jobs older than 10 mins
            now = time.time()
            keys_to_del = [
                k for k, v in _jobs_db.items() if (now - v.get("created_at", 0)) > 600
            ]
            for k in keys_to_del:
                del _jobs_db[k]

        job_id = uuid.uuid4().hex
        _jobs_db[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "created_at": time.time(),
            "progress": 0,
            "result": None,
            "error": None,
        }

    def _worker(jid: str, req_body: GenerateImageRequest, base_url_str: str):
        gen = get_generator()
        with _jobs_lock:
            if jid in _jobs_db:
                _jobs_db[jid]["status"] = "processing"

        try:
            return_b64 = req_body.response_format in ("b64_json", "both")
            g_req = GenerationRequest(
                prompt=req_body.prompt,
                negative_prompt=req_body.negative_prompt,
                width=req_body.width,
                height=req_body.height,
                num_inference_steps=req_body.num_inference_steps,
                true_cfg_scale=req_body.true_cfg_scale,
                seed=req_body.seed,
                style_preset=req_body.style_preset,
                return_base64=return_b64,
                save_to_disk=True,
            )
            res = gen.generate(g_req)
            with _jobs_lock:
                if jid in _jobs_db:
                    if res.success:
                        _jobs_db[jid]["status"] = "completed"
                        _jobs_db[jid]["result"] = {
                            "filename": res.filename,
                            "image_url": f"{base_url_str}/outputs/{res.filename}",
                            "b64_json": res.base64_data if return_b64 else None,
                            "elapsed_seconds": res.elapsed_seconds,
                            "seed": res.seed_used,
                            "prompt_used": res.prompt_used,
                        }
                    else:
                        _jobs_db[jid]["status"] = "failed"
                        _jobs_db[jid]["error"] = res.error
        except Exception as exc:
            with _jobs_lock:
                if jid in _jobs_db:
                    _jobs_db[jid]["status"] = "failed"
                    _jobs_db[jid]["error"] = str(exc)

    base_url = str(request.base_url).rstrip("/")
    background_tasks.add_task(_worker, job_id, body, base_url)
    return {"job_id": job_id, "status": "queued", "check_status_url": f"/api/v1/jobs/{job_id}"}


@app.get("/api/v1/jobs/{job_id}", tags=["Async Queue"])
async def get_job_status(job_id: str):
    """Check the status of an async image generation job."""
    with _jobs_lock:
        if job_id not in _jobs_db:
            raise HTTPException(status_code=404, detail="Job ID not found")
        return _jobs_db[job_id]


@app.get("/api/v1/history", tags=["Gallery"])
async def get_generation_history(
    request: Request,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    """Retrieve history of generated images with metadata for mobile gallery."""
    base_url = str(request.base_url).rstrip("/")
    files = list(OUTPUTS_DIR.glob("*.png"))
    files.sort(key=lambda x: x.stat().st_mtime, reverse=True)

    total = len(files)
    paginated = files[offset : offset + limit]

    items = []
    for f in paginated:
        stat = f.stat()
        items.append(
            {
                "filename": f.name,
                "image_url": f"{base_url}/outputs/{f.name}",
                "download_url": f"{base_url}/api/download/{f.name}",
                "size_bytes": stat.st_size,
                "created_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            }
        )

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "images": items,
    }


@app.delete(
    "/api/v1/images/{filename}",
    tags=["Gallery"],
    dependencies=[Depends(verify_api_key)],
)
async def delete_image(filename: str):
    """Delete a generated image from server storage."""
    file_path = OUTPUTS_DIR / filename
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Image not found")
    try:
        file_path.unlink()
        return {"success": True, "message": f"Deleted {filename}"}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to delete image: {exc}")


@app.get("/api/download/{filename}", tags=["Gallery"])
async def download_image(filename: str):
    """Download full-resolution image file directly."""
    file_path = OUTPUTS_DIR / filename
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Image file not found")
    return FileResponse(
        file_path,
        media_type="image/png",
        filename=filename,
        headers={"Cache-Control": "public, max-age=31536000"},
    )


# ==========================================
# OpenAI DALL-E Standard Endpoint
# ==========================================


if ENABLE_OPENAI_API:

    @app.post(
        "/v1/images/generations",
        response_model=OpenAIImagesResponse,
        tags=["OpenAI Compatibility"],
        dependencies=[Depends(verify_api_key)],
    )
    async def openai_compatible_generation(
        request: Request, body: OpenAIGenerationRequest
    ):
        """
        OpenAI DALL-E 3 API Compatibility:
        Allows any mobile app with an existing OpenAI client to use local Qwen-Image.
        """
        gen = get_generator()
        if not gen.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="Model is still initializing in GPU memory.",
            )

        # Parse width/height from size string e.g. "512x512"
        w, h = DEFAULT_WIDTH, DEFAULT_HEIGHT
        if body.size:
            parts = body.size.lower().split("x")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                w, h = int(parts[0]), int(parts[1])

        return_b64 = body.response_format == "b64_json"

        req = GenerationRequest(
            prompt=body.prompt,
            width=w,
            height=h,
            num_inference_steps=DEFAULT_STEPS,
            style_preset=body.style,
            return_base64=return_b64,
            save_to_disk=True,
        )

        loop = asyncio.get_running_loop()
        res: GenerationResult = await loop.run_in_executor(None, gen.generate, req)

        if not res.success:
            raise HTTPException(status_code=500, detail=res.error or "Generation failed")

        base_url = str(request.base_url).rstrip("/")
        item = OpenAIImageItem(
            url=f"{base_url}/outputs/{res.filename}" if not return_b64 else None,
            b64_json=res.base64_data if return_b64 else None,
            revised_prompt=res.prompt_used,
        )

        return OpenAIImagesResponse(created=int(time.time()), data=[item])


def run_server():
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=HOST,
        port=PORT,
        reload=False,
        timeout_keep_alive=300,
    )


if __name__ == "__main__":
    run_server()
