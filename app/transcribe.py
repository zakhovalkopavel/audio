from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from faster_whisper.vad import VadOptions, get_speech_timestamps

from app.asr.vad_chunks import merge_speech_regions
from app.segments import Segment

SAMPLE_RATE = 16000
# Whisper works best on ~30s windows; cut on pauses (VAD), not fixed clocks
MAX_CHUNK_SEC = 30.0
MAX_GAP_SEC = 0.75

__all__ = ["Segment", "SAMPLE_RATE", "iter_segments", "get_whisper_model"]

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
    resume_after_sec: float = 0.0,
    start_index: int = 0,
    on_chunk_done=None,
) -> Iterator[Segment]:
    """
    Yield transcribed segments as they are produced.

    When multilingual=True (default), speech is split with VAD on pauses
    (variable-length phrase-ish chunks, capped ~30s), language is detected
    per chunk, then that chunk is transcribed.

    initial_prompt / hotwords bias decoding toward domain terms (e.g. budo).
    resume_after_sec skips VAD chunks already covered by a checkpoint.
    on_chunk_done(end_sec) is called after each finished VAD chunk.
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
        chunks = merge_speech_regions(
            vad_ts,
            sampling_rate=SAMPLE_RATE,
            max_chunk_sec=MAX_CHUNK_SEC,
            max_gap_sec=MAX_GAP_SEC,
        )
    else:
        chunks = [(0, len(audio))]

    if not chunks:
        return

    index = start_index
    for chunk_start, chunk_end in chunks:
        if (chunk_end / SAMPLE_RATE) <= resume_after_sec + 1e-3:
            continue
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
        except ValueError as exc:
            # Prompt/hotwords overflow Whisper's 448-token text context
            msg = str(exc)
            if "position encodings" not in msg and "448" not in msg:
                raise
            transcribe_kwargs.pop("initial_prompt", None)
            transcribe_kwargs.pop("hotwords", None)
            print(
                "Whisper dictionary prompt too long for context; "
                "retrying chunk without initial_prompt/hotwords",
                flush=True,
            )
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
        if on_chunk_done is not None:
            on_chunk_done(chunk_end / SAMPLE_RATE)
