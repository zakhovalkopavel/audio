from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

from app.segments import Segment
from app.transcribe import iter_segments as whisper_iter_segments


def iter_segments(
    audio_path: Path,
    *,
    languages: list[str] | None = None,
    autodetect: bool = True,
    dictionary: dict | None = None,
    **_kwargs,
) -> Iterator[Segment]:
    """Local Whisper large-v3 (or WHISPER_MODEL) via faster-whisper."""
    model_size = os.environ.get("WHISPER_MODEL", "large-v3")
    device = os.environ.get("DEVICE", "cpu")
    # Prefer CUDA when available for local GPU runs
    try:
        import torch

        if device == "cpu" and torch.cuda.is_available():
            device = "cuda"
    except Exception:
        pass

    compute_type = os.environ.get(
        "COMPUTE_TYPE",
        "float16" if device == "cuda" else "int8",
    )

    dict_payload = dictionary or {}
    initial_prompt = dict_payload.get("initial_prompt") or None
    hotwords = dict_payload.get("hotwords") or None

    source_lang = None
    multilingual = True
    if not autodetect and languages:
        # Prefer first selected language as Whisper force-lang when single;
        # multi → keep multilingual chunk detect constrained by model.
        if len(languages) == 1:
            source_lang = languages[0]
            multilingual = False
        else:
            multilingual = True

    resume_after_sec = float(_kwargs.get("resume_after_sec") or 0.0)
    start_index = int(_kwargs.get("start_index") or 0)
    on_chunk_done = _kwargs.get("on_chunk_done")

    yield from whisper_iter_segments(
        audio_path,
        model_size=model_size,
        source_lang=source_lang,
        device=device,
        compute_type=compute_type,
        multilingual=multilingual,
        initial_prompt=initial_prompt,
        hotwords=hotwords,
        resume_after_sec=resume_after_sec,
        start_index=start_index,
        on_chunk_done=on_chunk_done,
    )
