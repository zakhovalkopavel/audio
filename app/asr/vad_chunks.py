from __future__ import annotations

"""
VAD-based audio chunking: split on pauses between speech.

Chunks are speech spans (variable length), merged across short gaps, and
capped by max_chunk_sec so a long monologue still respects model limits.
"""

from pathlib import Path

import numpy as np
from faster_whisper.audio import decode_audio
from faster_whisper.vad import VadOptions, get_speech_timestamps

SAMPLE_RATE = 16000
DEFAULT_MAX_GAP_SEC = 0.75
DEFAULT_MIN_SILENCE_MS = 400


def merge_speech_regions(
    timestamps: list[dict],
    *,
    sampling_rate: int = SAMPLE_RATE,
    max_chunk_sec: float = 30.0,
    max_gap_sec: float = DEFAULT_MAX_GAP_SEC,
) -> list[tuple[int, int]]:
    """
    Merge VAD speech regions into chunks of at most max_chunk_sec.

    A new chunk starts when the silence gap exceeds max_gap_sec, or when
    adding the next region would exceed max_chunk_sec.
    """
    if not timestamps:
        return []

    max_chunk = int(max_chunk_sec * sampling_rate)
    max_gap = int(max_gap_sec * sampling_rate)
    chunks: list[tuple[int, int]] = []
    cur_start = int(timestamps[0]["start"])
    cur_end = int(timestamps[0]["end"])

    for ts in timestamps[1:]:
        start = int(ts["start"])
        end = int(ts["end"])
        gap = start - cur_end
        if gap <= max_gap and (end - cur_start) <= max_chunk:
            cur_end = end
        else:
            chunks.append((cur_start, cur_end))
            cur_start, cur_end = start, end
    chunks.append((cur_start, cur_end))
    return chunks


def plan_vad_chunks(
    audio_path: Path,
    *,
    max_chunk_sec: float,
    max_gap_sec: float = DEFAULT_MAX_GAP_SEC,
    min_silence_ms: int = DEFAULT_MIN_SILENCE_MS,
    sampling_rate: int = SAMPLE_RATE,
) -> list[tuple[float, float]]:
    """
    Return (start_sec, end_sec) ranges cut on silence between phrases.

    Falls back to a single full-file range if VAD finds no speech.
    """
    audio = decode_audio(str(audio_path), sampling_rate=sampling_rate)
    if isinstance(audio, np.ndarray) and audio.ndim > 1:
        audio = audio.mean(axis=0)

    vad_ts = get_speech_timestamps(
        audio,
        vad_options=VadOptions(min_silence_duration_ms=min_silence_ms),
        sampling_rate=sampling_rate,
    )
    sample_chunks = merge_speech_regions(
        vad_ts,
        sampling_rate=sampling_rate,
        max_chunk_sec=max_chunk_sec,
        max_gap_sec=max_gap_sec,
    )
    if not sample_chunks:
        duration = float(len(audio)) / float(sampling_rate)
        return [(0.0, duration)] if duration > 0 else []

    return [
        (start / float(sampling_rate), end / float(sampling_rate))
        for start, end in sample_chunks
    ]
