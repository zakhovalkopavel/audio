from __future__ import annotations

import os
import shutil
import subprocess


def has_nvidia_gpu() -> bool:
    """True when an NVIDIA GPU is available for local ASR acceleration."""
    try:
        import torch

        if torch.cuda.is_available():
            return True
    except Exception:
        pass

    if shutil.which("nvidia-smi") is None:
        return False
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return result.returncode == 0 and bool(result.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def resolve_runtime(preferred: str | None = None) -> str:
    """
    Resolve ASR_RUNTIME to 'local' or 'modal'.
    auto → local if GPU else modal.
    """
    raw = (preferred or os.environ.get("ASR_RUNTIME", "auto")).strip().lower()
    if raw in {"local", "modal"}:
        return raw
    if raw != "auto":
        raise ValueError(
            f"ASR_RUNTIME must be auto|local|modal, got {raw!r}"
        )
    return "local" if has_nvidia_gpu() else "modal"


def device_summary(*, runtime: str | None = None) -> str:
    gpu = has_nvidia_gpu()
    resolved = resolve_runtime(runtime)
    where = (
        "cloud GPU (Modal)"
        if resolved == "modal"
        else ("local GPU" if gpu else "local CPU")
    )
    return (
        f"host_gpu={'yes' if gpu else 'no'} "
        f"runtime={resolved} compute={where}"
    )
