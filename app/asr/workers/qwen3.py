from __future__ import annotations

from pathlib import Path
from typing import Iterator

from app.segments import Segment


def iter_segments(
    audio_path: Path,
    *,
    languages: list[str] | None = None,
    autodetect: bool = True,
    dictionary: dict | None = None,
    **_kwargs,
) -> Iterator[Segment]:
    prompt = (dictionary or {}).get("prompt") or ""
    raise NotImplementedError(
        "Qwen3-ASR 1.7B worker is not wired yet. "
        f"Would use prompt_context={prompt[:80]!r}… "
        f"langs={languages} autodetect={autodetect} audio={audio_path}"
    )
    yield  # pragma: no cover
