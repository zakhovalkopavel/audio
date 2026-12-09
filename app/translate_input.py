from __future__ import annotations

"""Load translate units from stats JSON, SRT, or plain text."""

import json
from dataclasses import dataclass
from pathlib import Path

from app.lang_detect import detect_language
from app.srt import read_srt


@dataclass
class TranslateUnit:
    text: str
    language: str
    start: float | None = None
    end: float | None = None
    index: int = 0


def _stem_for(path: Path) -> str:
    name = path.name
    if name.endswith(".stats.json"):
        return name[: -len(".stats.json")]
    if name.endswith(".origin.srt"):
        return name[: -len(".origin.srt")]
    return path.stem


def output_stem(path: Path) -> str:
    return _stem_for(path)


def detect_input_kind(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".stats.json") or (
        path.suffix.lower() == ".json" and "stats" in name
    ):
        return "stats"
    if path.suffix.lower() == ".srt":
        return "srt"
    return "text"


def load_units(
    path: Path,
    *,
    source_lang_override: str | None = None,
) -> tuple[str, list[TranslateUnit]]:
    """
    Returns (kind, units). kind is stats|srt|text.
    """
    kind = detect_input_kind(path)
    override = (
        source_lang_override.lower().split("-")[0] if source_lang_override else None
    )

    if kind == "stats":
        data = json.loads(path.read_text(encoding="utf-8"))
        segments = data.get("segments") or []
        units: list[TranslateUnit] = []
        for i, seg in enumerate(segments):
            text = (seg.get("text") or "").strip()
            if not text:
                continue
            lang = override or (seg.get("language") or "en")
            lang = str(lang).lower().split("-")[0]
            units.append(
                TranslateUnit(
                    text=text,
                    language=lang,
                    start=float(seg.get("start", 0.0)),
                    end=float(seg.get("end", 0.0)),
                    index=int(seg.get("index", i + 1)),
                )
            )
        return kind, units

    if kind == "srt":
        cues = read_srt(path)
        units = []
        for i, (start, end, text) in enumerate(cues, start=1):
            lang = override or detect_language(text)
            units.append(
                TranslateUnit(
                    text=text,
                    language=lang,
                    start=start,
                    end=end,
                    index=i,
                )
            )
        return kind, units

    # Plain text — split on blank lines (paragraphs), else lines
    raw = path.read_text(encoding="utf-8")
    chunks = [c.strip() for c in raw.split("\n\n") if c.strip()]
    if len(chunks) <= 1:
        chunks = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    units = []
    for i, text in enumerate(chunks, start=1):
        lang = override or detect_language(text)
        units.append(
            TranslateUnit(text=text, language=lang, start=None, end=None, index=i)
        )
    return kind, units
