from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence


def format_timestamp(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    millis = int(round(seconds * 1000))
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def write_srt(
    path: Path,
    segments: Sequence[tuple[float, float, str]],
) -> Path:
    """Write segments as (start, end, text) to an SRT file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    index = 1
    for start, end, text in segments:
        text = (text or "").strip()
        if not text:
            continue
        lines.append(str(index))
        lines.append(f"{format_timestamp(start)} --> {format_timestamp(end)}")
        lines.append(text)
        lines.append("")
        index += 1
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def zip_timed_texts(
    times: Iterable[tuple[float, float]],
    texts: Iterable[str],
) -> list[tuple[float, float, str]]:
    return [(start, end, text) for (start, end), text in zip(times, texts)]
