from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Sequence


_TS = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*"
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)


def format_timestamp(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    millis = int(round(seconds * 1000))
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def parse_timestamp(value: str) -> float:
    parts = value.strip().replace(".", ",").split(",")
    hms = parts[0].split(":")
    hours, minutes, secs = (int(hms[0]), int(hms[1]), int(hms[2]))
    ms = int(parts[1]) if len(parts) > 1 else 0
    return hours * 3600 + minutes * 60 + secs + ms / 1000.0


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


def read_srt(path: Path) -> list[tuple[float, float, str]]:
    """Parse an SRT into (start, end, text) cues."""
    raw = path.read_text(encoding="utf-8")
    blocks = re.split(r"\n\s*\n", raw.strip(), flags=re.MULTILINE)
    cues: list[tuple[float, float, str]] = []
    for block in blocks:
        lines = [ln.rstrip() for ln in block.splitlines() if ln.strip() != ""]
        if not lines:
            continue
        # Optional leading index
        if lines[0].isdigit() and len(lines) >= 2:
            lines = lines[1:]
        if not lines:
            continue
        match = _TS.search(lines[0])
        if not match:
            continue
        start = (
            int(match.group(1)) * 3600
            + int(match.group(2)) * 60
            + int(match.group(3))
            + int(match.group(4)) / 1000.0
        )
        end = (
            int(match.group(5)) * 3600
            + int(match.group(6)) * 60
            + int(match.group(7))
            + int(match.group(8)) / 1000.0
        )
        text = "\n".join(lines[1:]).strip()
        if text:
            cues.append((start, end, text))
    return cues


def zip_timed_texts(
    times: Iterable[tuple[float, float]],
    texts: Iterable[str],
) -> list[tuple[float, float, str]]:
    return [(start, end, text) for (start, end), text in zip(times, texts)]
