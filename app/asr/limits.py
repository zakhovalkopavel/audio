from __future__ import annotations

"""Per-model audio limit checks and request chunk planning."""

import math
import wave
from dataclasses import dataclass
from pathlib import Path

from app.asr.registry import AudioLimits, ModelSpec


@dataclass(frozen=True)
class AudioProbe:
    path: Path
    duration_sec: float
    size_bytes: int
    sample_rate: int
    channels: int


@dataclass(frozen=True)
class LimitCheck:
    ok_for_single_request: bool
    must_chunk: bool
    chunk_seconds: float | None
    messages: list[str]
    probe: AudioProbe


def probe_wav(path: Path) -> AudioProbe:
    size = path.stat().st_size
    with wave.open(str(path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        channels = wf.getnchannels()
        duration = frames / float(rate) if rate else 0.0
    return AudioProbe(
        path=path,
        duration_sec=duration,
        size_bytes=size,
        sample_rate=rate,
        channels=channels,
    )


def format_limits(limits: AudioLimits) -> str:
    parts: list[str] = []
    if limits.max_request_seconds is not None:
        parts.append(f"max {limits.max_request_seconds:g}s/request")
    if limits.max_request_bytes is not None:
        mb = limits.max_request_bytes / (1024 * 1024)
        parts.append(f"max {mb:g}MB/request")
    if limits.prefer_chunk_seconds is not None:
        parts.append(f"infer ~{limits.prefer_chunk_seconds:g}s chunks")
    if limits.notes:
        parts.append(limits.notes)
    return "; ".join(parts) if parts else "no hard caps recorded"


def verify_audio_for_model(spec: ModelSpec, audio_path: Path) -> LimitCheck:
    """
    Compare WAV size/duration to the selected model's limits.
    Sets must_chunk when a single request would exceed caps.
    """
    probe = probe_wav(audio_path)
    limits = spec.audio_limits
    messages: list[str] = [
        f"audio: {probe.duration_sec:.1f}s, "
        f"{probe.size_bytes / (1024 * 1024):.2f} MiB, "
        f"{probe.sample_rate} Hz mono={probe.channels == 1}"
    ]
    messages.append(f"limits[{spec.id}]: {format_limits(limits)}")

    over_time = (
        limits.max_request_seconds is not None
        and probe.duration_sec > limits.max_request_seconds
    )
    over_bytes = (
        limits.max_request_bytes is not None
        and probe.size_bytes > limits.max_request_bytes
    )

    chunk_seconds: float | None = limits.prefer_chunk_seconds
    must_chunk = False

    if over_time:
        messages.append(
            f"exceeds max_request_seconds "
            f"({probe.duration_sec:.1f}s > {limits.max_request_seconds:g}s) "
            "→ will send/process as VAD chunks (split on pauses)"
        )
        must_chunk = True
        if chunk_seconds is None:
            chunk_seconds = float(limits.max_request_seconds)

    if over_bytes:
        messages.append(
            f"exceeds max_request_bytes "
            f"({probe.size_bytes} > {limits.max_request_bytes}) "
            "→ will send/process as VAD chunks (split on pauses)"
        )
        must_chunk = True
        if chunk_seconds is None and limits.max_request_bytes:
            # Estimate seconds from bytes at this WAV bitrate
            bytes_per_sec = max(1, probe.size_bytes / max(probe.duration_sec, 0.001))
            # stay ~90% under byte cap
            chunk_seconds = (limits.max_request_bytes * 0.9) / bytes_per_sec

    if not must_chunk and chunk_seconds is not None:
        messages.append(
            f"single transfer OK; inference prefers VAD windows "
            f"≤~{chunk_seconds:g}s (cut on silence)"
        )
    elif not must_chunk:
        messages.append("single transfer OK (within documented caps)")

    if must_chunk and chunk_seconds is not None and chunk_seconds <= 0:
        chunk_seconds = 30.0

    return LimitCheck(
        ok_for_single_request=not must_chunk,
        must_chunk=must_chunk,
        chunk_seconds=chunk_seconds,
        messages=messages,
        probe=probe,
    )


def plan_time_chunks(
    duration_sec: float,
    chunk_seconds: float,
) -> list[tuple[float, float]]:
    """Return (start, end) second ranges covering [0, duration)."""
    if chunk_seconds <= 0 or duration_sec <= chunk_seconds:
        return [(0.0, duration_sec)]
    n = int(math.ceil(duration_sec / chunk_seconds))
    ranges: list[tuple[float, float]] = []
    for i in range(n):
        start = i * chunk_seconds
        end = min(duration_sec, (i + 1) * chunk_seconds)
        if end > start:
            ranges.append((start, end))
    return ranges


def write_wav_slice(
    source: Path,
    dest: Path,
    *,
    start_sec: float,
    end_sec: float,
) -> Path:
    """Write a mono/stereo PCM slice of a WAV file."""
    with wave.open(str(source), "rb") as src:
        rate = src.getframerate()
        channels = src.getnchannels()
        sampwidth = src.getsampwidth()
        start_f = int(start_sec * rate)
        end_f = int(end_sec * rate)
        src.setpos(max(0, start_f))
        frames = src.readframes(max(0, end_f - start_f))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(sampwidth)
        out.setframerate(rate)
        out.writeframes(frames)
    return dest
