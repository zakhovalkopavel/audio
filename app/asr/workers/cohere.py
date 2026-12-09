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
    _ = dictionary  # Cohere has no custom vocabulary
    raise NotImplementedError(
        "Cohere Transcribe 2 worker is not wired yet. "
        f"langs={languages} autodetect={autodetect} audio={audio_path}"
    )
    yield  # pragma: no cover
