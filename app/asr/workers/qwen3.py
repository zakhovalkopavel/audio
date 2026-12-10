from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import soundfile as sf

from app.segments import Segment

# ISO 639-1 → English name (Qwen accepts either; names match their docs)
_LANG_NAMES: dict[str, str] = {
    "zh": "Chinese",
    "en": "English",
    "yue": "Cantonese",
    "ar": "Arabic",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "pt": "Portuguese",
    "id": "Indonesian",
    "it": "Italian",
    "ko": "Korean",
    "ru": "Russian",
    "th": "Thai",
    "vi": "Vietnamese",
    "ja": "Japanese",
    "tr": "Turkish",
    "hi": "Hindi",
    "ms": "Malay",
    "nl": "Dutch",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "pl": "Polish",
    "cs": "Czech",
    "fil": "Filipino",
    "fa": "Persian",
    "el": "Greek",
    "hu": "Hungarian",
    "mk": "Macedonian",
    "ro": "Romanian",
}

_asr = None
_asr_has_aligner = False


def _device() -> str:
    device = os.environ.get("DEVICE", "cpu")
    try:
        import torch

        if device == "cpu" and torch.cuda.is_available():
            return "cuda:0"
        if device in {"cuda", "gpu"}:
            return "cuda:0"
    except Exception:
        pass
    return device if device.startswith("cuda") else "cpu"


def _dtype():
    import torch

    return torch.bfloat16 if _device().startswith("cuda") else torch.float32


def get_qwen_model():
    """Lazy singleton — Modal container reuses after first cold start."""
    global _asr, _asr_has_aligner
    if _asr is not None:
        return _asr

    from qwen_asr import Qwen3ASRModel

    model_id = os.environ.get("QWEN_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")
    aligner_id = os.environ.get(
        "QWEN_ALIGNER_MODEL", "Qwen/Qwen3-ForcedAligner-0.6B"
    )
    device = _device()
    dtype = _dtype()
    try:
        max_new = int(os.environ.get("QWEN_MAX_NEW_TOKENS", "2048"))
    except ValueError:
        max_new = 2048

    kwargs: dict[str, Any] = {
        "dtype": dtype,
        "device_map": device if device.startswith("cuda") else "cpu",
        "max_inference_batch_size": 8,
        "max_new_tokens": max_new,
    }
    # Timestamps need the forced aligner (GPU strongly preferred)
    if device.startswith("cuda"):
        kwargs["forced_aligner"] = aligner_id
        kwargs["forced_aligner_kwargs"] = {
            "dtype": dtype,
            "device_map": device,
        }
        _asr_has_aligner = True
    else:
        _asr_has_aligner = False
        print(
            "Qwen3-ASR: no CUDA — timestamps disabled (ForcedAligner skipped)",
            flush=True,
        )

    print(f"Loading Qwen3-ASR ({model_id}) on {device}…", flush=True)
    _asr = Qwen3ASRModel.from_pretrained(model_id, **kwargs)
    return _asr


def _force_language(
    languages: list[str] | None,
    autodetect: bool,
) -> str | None:
    if autodetect or not languages:
        return None
    if len(languages) != 1:
        # Multi-select → leave LID on; eligibility already filtered the set
        return None
    code = languages[0].lower().split("-")[0]
    return _LANG_NAMES.get(code, code)


def _normalize_lang(raw: str | None) -> str:
    if not raw:
        return "und"
    text = raw.strip()
    lower = text.lower()
    for code, name in _LANG_NAMES.items():
        if lower == code or lower == name.lower():
            return code
    return lower[:8]


def _audio_duration_sec(path: Path) -> float:
    info = sf.info(str(path))
    if info.samplerate <= 0:
        return 0.0
    return float(info.frames) / float(info.samplerate)


def _group_word_timestamps(
    stamps: list[Any],
    *,
    max_seg_sec: float = 6.0,
    max_gap_sec: float = 0.6,
) -> list[tuple[float, float, str]]:
    """Merge word timestamps into subtitle-sized cues."""
    if not stamps:
        return []

    cues: list[tuple[float, float, str]] = []
    cur_words: list[str] = []
    cur_start = float(stamps[0].start_time)
    cur_end = float(stamps[0].end_time)

    for i, w in enumerate(stamps):
        start = float(w.start_time)
        end = float(w.end_time)
        text = (getattr(w, "text", None) or "").strip()
        if not text:
            continue

        if not cur_words:
            cur_words = [text]
            cur_start, cur_end = start, end
            continue

        gap = start - cur_end
        span = end - cur_start
        if gap > max_gap_sec or span > max_seg_sec:
            cues.append((cur_start, cur_end, " ".join(cur_words)))
            cur_words = [text]
            cur_start, cur_end = start, end
        else:
            cur_words.append(text)
            cur_end = end

    if cur_words:
        cues.append((cur_start, cur_end, " ".join(cur_words)))
    return cues


def iter_segments(
    audio_path: Path,
    *,
    languages: list[str] | None = None,
    autodetect: bool = True,
    dictionary: dict | None = None,
    **_kwargs,
) -> Iterator[Segment]:
    """
    Qwen3-ASR 1.7B via `qwen-asr` (transformers backend).

    Dictionary format `prompt_context` → `context=` bias.
    Word timestamps via ForcedAligner when GPU is available; otherwise one
    cue spanning the whole file.
    """
    asr = get_qwen_model()
    context = (dictionary or {}).get("prompt") or ""
    language = _force_language(languages, autodetect)

    # Load as (ndarray, sr) so Modal temp paths work without extra IO quirks
    wav, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if isinstance(wav, np.ndarray) and wav.ndim > 1:
        wav = wav.mean(axis=1).astype(np.float32)

    results = asr.transcribe(
        audio=(wav, int(sr)),
        language=language,
        context=context or None,
        return_time_stamps=_asr_has_aligner,
    )
    if not results:
        return

    result = results[0]
    lang = _normalize_lang(getattr(result, "language", None) or language)
    text = (getattr(result, "text", None) or "").strip()
    stamps = getattr(result, "time_stamps", None) if _asr_has_aligner else None

    resume_after_sec = float(_kwargs.get("resume_after_sec") or 0.0)
    start_index = int(_kwargs.get("start_index") or 0)
    on_chunk_done = _kwargs.get("on_chunk_done")

    cues = _group_word_timestamps(list(stamps or []))
    if not cues:
        if not text:
            return
        duration = _audio_duration_sec(audio_path)
        cues = [(0.0, max(duration, 0.01), text)]

    index = start_index
    last_end = resume_after_sec
    for start, end, cue_text in cues:
        if float(end) <= resume_after_sec + 1e-3:
            continue
        index += 1
        last_end = float(end)
        yield Segment(
            index=index,
            start=float(start),
            end=float(end),
            text=cue_text,
            language=lang,
            language_probability=1.0 if language else 0.85,
            avg_logprob=0.0,
            no_speech_prob=0.0,
            compression_ratio=0.0,
            temperature=0.0,
        )
    if on_chunk_done is not None and index > start_index:
        on_chunk_done(last_end)
