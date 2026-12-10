from __future__ import annotations

"""Versioned ASR output paths: media + model + datetime."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


def run_timestamp(when: datetime | None = None) -> str:
    """Local timestamp suitable for filenames: YYYYMMDD-HHMMSS."""
    dt = when or datetime.now().astimezone()
    return dt.strftime("%Y%m%d-%H%M%S")


def version_stem(media_stem: str, model_id: str, *, when: datetime | None = None) -> str:
    """e.g. Budo.whisper-large-v3.20261210-020530"""
    return f"{media_stem}.{model_id}.{run_timestamp(when)}"


@dataclass(frozen=True)
class AsrOutputPaths:
    version_stem: str
    stamp: str
    model_id: str
    origin: Path
    stats: Path
    latest_origin: Path
    latest_stats: Path


def asr_output_paths(
    out_dir: Path,
    media_stem: str,
    model_id: str,
    *,
    when: datetime | None = None,
) -> AsrOutputPaths:
    """
    Versioned paths plus unversioned “latest” aliases for the same media stem.

    Versioned files are never overwritten across runs/models.
    Latest aliases always point at this run’s content (rewritten each time).
    """
    stamp = run_timestamp(when)
    stamped = f"{media_stem}.{model_id}.{stamp}"
    return AsrOutputPaths(
        version_stem=stamped,
        stamp=stamp,
        model_id=model_id,
        origin=out_dir / f"{stamped}.origin.srt",
        stats=out_dir / f"{stamped}.stats.json",
        latest_origin=out_dir / f"{media_stem}.origin.srt",
        latest_stats=out_dir / f"{media_stem}.stats.json",
    )
