"""Shared utilities."""

import time
import uuid
from datetime import datetime
from pathlib import Path

from app.config import OUTPUTS_DIR


def generate_output_filename(prefix: str = "qwen") -> str:
    """Create a unique output filename."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    short_id = uuid.uuid4().hex[:8]
    return f"{prefix}_{timestamp}_{short_id}.png"


def get_output_path(filename: str) -> Path:
    """Resolve full path for an output image."""
    return OUTPUTS_DIR / filename


def ensure_outputs_dir() -> Path:
    """Ensure outputs directory exists."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUTS_DIR


class Timer:
    """Simple elapsed-time helper."""

    def __init__(self) -> None:
        self._start = time.perf_counter()

    def elapsed_seconds(self) -> float:
        return round(time.perf_counter() - self._start, 2)
