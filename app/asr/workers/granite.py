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
    keywords = (dictionary or {}).get("keywords") or []
    raise NotImplementedError(
        "IBM Granite Speech 5.0 2B worker is not wired yet. "
        f"Would bias keywords={len(keywords)} "
        f"langs={languages} autodetect={autodetect} audio={audio_path}"
    )
    yield  # pragma: no cover
