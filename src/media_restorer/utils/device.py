"""ROCm/CUDA device selection, autocast context, and explicit VRAM cleanup."""

from __future__ import annotations

import contextlib
import gc
from typing import Iterator

import torch


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve runtime device. On AMD ROCm, PyTorch exposes the GPU via 'cuda'."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    """Map string dtype to torch.dtype, safely falling back to float32 on CPU."""
    if device.type == "cpu":
        return torch.float32
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    dtype = mapping.get(dtype_name.lower(), torch.bfloat16)
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        return torch.float16
    return dtype


@contextlib.contextmanager
def autocast_context(device: torch.device, dtype: torch.dtype) -> Iterator[None]:
    """Safe mixed-precision autocast context for ROCm/CUDA/CPU."""
    if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16):
        with torch.autocast(device_type="cuda", dtype=dtype):
            yield
    else:
        yield


def clear_vram() -> None:
    """Force garbage collection and release cached ROCm/CUDA allocator blocks."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def describe_device(device: torch.device) -> str:
    """Return a human-readable summary of the active device and VRAM."""
    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        vram_gb = props.total_memory / (1024 ** 3)
        backend = "ROCm/HIP" if getattr(torch.version, "hip", None) else "CUDA"
        return f"{props.name} ({vram_gb:.1f} GB VRAM, {backend})"
    return "CPU"
