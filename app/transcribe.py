from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from faster_whisper.vad import VadOptions, get_speech_timestamps

SAMPLE_RATE = 16000
# Whisper works best on ~30s windows
MAX_CHUNK_SEC = 30.0
MAX_GAP_SEC = 0.75


@dataclass
class Segment:
    index: int
    start: float
    end: float
    text: str
    language: str
    language_probability: float
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float
    temperature: float
    translations: dict[str, str] = field(default_factory=dict)

    def stats_dict(self) -> dict:
        data = asdict(self)
        return data


_model: WhisperModel | None = None


def _models_dir() -> Path:
    return Path(os.environ.get("MODELS_DIR", "/models"))


def get_whisper_model(
    model_size: str | None = None,
    device: str | None = None,
    compute_type: str | None = None,
) -> WhisperModel:
    global _model
    if _model is not None:
        return _model

    model_size = model_size or os.environ.get("WHISPER_MODEL", "small")
    device = device or os.environ.get("DEVICE", "cpu")
    compute_type = compute_type or os.environ.get("COMPUTE_TYPE", "int8")
    download_root = str(_models_dir() / "whisper")

    _model = WhisperModel(
        model_size,
        device=device,
        compute_type=compute_type,
        download_root=download_root,
    )
    return _model


def _merge_speech_chunks(
    timestamps: list[dict],
    *,
    sampling_rate: int = SAMPLE_RATE,
    max_chunk_sec: float = MAX_CHUNK_SEC,
    max_gap_sec: float = MAX_GAP_SEC,
) -> list[tuple[int, int]]:
    """Merge VAD speech regions into chunks of at most max_chunk_sec."""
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


def _detect_chunk_language(
    model: WhisperModel,
    chunk: np.ndarray,
    forced_lang: str | None,
) -> tuple[str, float]:
    if forced_lang:
        return forced_lang, 1.0
    # Very short chunks are unreliable for language ID
    if chunk.size < SAMPLE_RATE * 0.3:
        return "en", 0.0
    language, probability, _top = model.detect_language(audio=chunk)
    return language, float(probability)


def iter_segments(
    audio_path: Path,
    *,
    model_size: str | None = None,
    source_lang: str | None = None,
    device: str | None = None,
    compute_type: str | None = None,
    multilingual: bool = True,
    initial_prompt: str | None = None,
    hotwords: str | None = None,
) -> Iterator[Segment]:
    """
    Yield transcribed segments as they are produced.

    When multilingual=True (default), speech is split with VAD, language is
    detected per chunk, then that chunk is transcribed — so mixed-language
    files are handled better than a single file-level language.

    initial_prompt / hotwords bias decoding toward domain terms (e.g. budo).
    """
    model = get_whisper_model(model_size, device, compute_type)
    audio = decode_audio(str(audio_path), sampling_rate=SAMPLE_RATE)
    if audio.ndim > 1:
        audio = audio.mean(axis=0)

    if multilingual and not source_lang:
        vad_ts = get_speech_timestamps(
            audio,
            vad_options=VadOptions(min_silence_duration_ms=400),
            sampling_rate=SAMPLE_RATE,
        )
        chunks = _merge_speech_chunks(vad_ts)
    else:
        chunks = [(0, len(audio))]

    if not chunks:
        return

    index = 0
    for chunk_start, chunk_end in chunks:
        chunk = audio[chunk_start:chunk_end]
        if chunk.size == 0:
            continue

        lang, lang_prob = _detect_chunk_language(model, chunk, source_lang)
        offset = chunk_start / SAMPLE_RATE

        transcribe_kwargs: dict = {
            "language": lang,
            "vad_filter": False,
            "beam_size": 5,
            "condition_on_previous_text": False,
        }
        if initial_prompt:
            transcribe_kwargs["initial_prompt"] = initial_prompt
        if hotwords:
            # Supported in recent faster-whisper; ignore if this build lacks it
            transcribe_kwargs["hotwords"] = hotwords

        try:
            segments_iter, _info = model.transcribe(chunk, **transcribe_kwargs)
        except TypeError:
            transcribe_kwargs.pop("hotwords", None)
            segments_iter, _info = model.transcribe(chunk, **transcribe_kwargs)

        for seg in segments_iter:
            text = (seg.text or "").strip()
            if not text:
                continue
            index += 1
            yield Segment(
                index=index,
                start=offset + float(seg.start),
                end=offset + float(seg.end),
                text=text,
                language=lang,
                language_probability=lang_prob,
                avg_logprob=float(seg.avg_logprob),
                no_speech_prob=float(seg.no_speech_prob),
                compression_ratio=float(seg.compression_ratio),
                temperature=float(seg.temperature),
            )
