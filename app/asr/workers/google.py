from __future__ import annotations

from pathlib import Path
from typing import Iterator

from app.google_asr import iter_segments as google_iter_segments
from app.segments import Segment


def iter_segments(
    audio_path: Path,
    *,
    languages: list[str] | None = None,
    autodetect: bool = True,
    dictionary: dict | None = None,
    **_kwargs,
) -> Iterator[Segment]:
    phrases = (dictionary or {}).get("phrases") or None
    source_lang = None
    if not autodetect and languages and len(languages) == 1:
        source_lang = languages[0]
    yield from google_iter_segments(
        audio_path,
        source_lang=source_lang,
        phrases=phrases,
    )
