from __future__ import annotations

import os
import wave
from pathlib import Path
from typing import Iterator

from app.transcribe import SAMPLE_RATE, Segment

# Sync recognize limit is ~1 minute; stay under it.
CHUNK_SECONDS = 50
# Google SpeechContext boost range is roughly 0–20
DEFAULT_BOOST = 15.0

LANG_MAP = {
    "en": "en-US",
    "fr": "fr-FR",
    "ru": "ru-RU",
    "ja": "ja-JP",
}


def _client():
    from google.api_core.client_options import ClientOptions
    from google.cloud import speech

    api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if api_key:
        return speech.SpeechClient(client_options=ClientOptions(api_key=api_key))

    # Empty path from compose would break ADC — treat as unset
    creds = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if creds:
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = creds
    else:
        os.environ.pop("GOOGLE_APPLICATION_CREDENTIALS", None)

    return speech.SpeechClient()


def _language_code(source_lang: str | None) -> str:
    if source_lang:
        return LANG_MAP.get(source_lang, source_lang)
    return os.environ.get("GOOGLE_SPEECH_LANGUAGE", "fr-FR")


def _alt_languages(primary: str) -> list[str]:
    raw = os.environ.get("GOOGLE_SPEECH_ALT_LANGUAGES", "en-US,ja-JP")
    alts = []
    for part in raw.split(","):
        code = part.strip()
        if code and code != primary:
            alts.append(code)
    return alts[:3]  # API allows a small number of alternatives


def _boost() -> float:
    try:
        return float(os.environ.get("GOOGLE_PHRASE_BOOST", str(DEFAULT_BOOST)))
    except ValueError:
        return DEFAULT_BOOST


def _read_wav_pcm(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        rate = wf.getframerate()
        width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if channels != 1 or width != 2:
        raise ValueError(
            f"Expected mono 16-bit WAV, got channels={channels} width={width}"
        )
    return frames, rate


def _iter_pcm_chunks(
    pcm: bytes,
    sample_rate: int,
    chunk_seconds: int = CHUNK_SECONDS,
) -> Iterator[tuple[bytes, float]]:
    bytes_per_sec = sample_rate * 2  # 16-bit mono
    chunk_bytes = chunk_seconds * bytes_per_sec
    offset = 0
    while offset < len(pcm):
        piece = pcm[offset : offset + chunk_bytes]
        start_sec = offset / bytes_per_sec
        yield piece, start_sec
        offset += chunk_bytes


def iter_segments(
    audio_path: Path,
    *,
    source_lang: str | None = None,
    phrases: list[str] | None = None,
) -> Iterator[Segment]:
    """
    Transcribe with Google Cloud Speech-to-Text, boosting dictionary phrases.
    Audio is split into short chunks so a local file works without GCS.
    """
    from google.cloud import speech

    client = _client()
    pcm, rate = _read_wav_pcm(audio_path)
    if rate != SAMPLE_RATE:
        # extract.py always writes 16 kHz; keep a clear error if that changes
        raise ValueError(f"Expected {SAMPLE_RATE} Hz WAV, got {rate}")

    primary = _language_code(source_lang)
    alts = _alt_languages(primary)
    boost = _boost()

    speech_contexts = []
    if phrases:
        speech_contexts.append(
            speech.SpeechContext(phrases=phrases, boost=boost)
        )

    model = os.environ.get("GOOGLE_SPEECH_MODEL", "latest_long").strip() or None

    config_kwargs = dict(
        encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
        sample_rate_hertz=rate,
        language_code=primary,
        alternative_language_codes=alts or None,
        enable_automatic_punctuation=True,
        enable_word_time_offsets=True,
        speech_contexts=speech_contexts or None,
        use_enhanced=os.environ.get("GOOGLE_SPEECH_ENHANCED", "true").lower()
        in ("1", "true", "yes"),
    )
    if model:
        config_kwargs["model"] = model

    # Remove None values some older client builds dislike
    config_kwargs = {k: v for k, v in config_kwargs.items() if v is not None}
    config = speech.RecognitionConfig(**config_kwargs)

    index = 0
    for chunk_pcm, chunk_offset in _iter_pcm_chunks(pcm, rate):
        audio = speech.RecognitionAudio(content=chunk_pcm)
        response = client.recognize(config=config, audio=audio)

        for result in response.results:
            if not result.alternatives:
                continue
            alt = result.alternatives[0]
            text = (alt.transcript or "").strip()
            if not text:
                continue

            if alt.words:
                start = chunk_offset + _duration_to_seconds(alt.words[0].start_time)
                end = chunk_offset + _duration_to_seconds(alt.words[-1].end_time)
            else:
                start = chunk_offset
                end = chunk_offset + max(1.0, len(chunk_pcm) / (rate * 2))

            conf = float(alt.confidence or 0.0)
            detected = primary.split("-")[0]
            if getattr(result, "language_code", None):
                detected = result.language_code.split("-")[0]

            index += 1
            yield Segment(
                index=index,
                start=start,
                end=max(end, start + 0.2),
                text=text,
                language=detected,
                language_probability=conf if conf > 0 else 1.0,
                avg_logprob=conf if conf > 0 else 0.0,
                no_speech_prob=0.0,
                compression_ratio=1.0,
                temperature=0.0,
            )


def _duration_to_seconds(value) -> float:
    if value is None:
        return 0.0
    # protobuf Duration or datetime.timedelta-like
    if hasattr(value, "total_seconds"):
        return float(value.total_seconds())
    seconds = getattr(value, "seconds", 0) or 0
    nanos = getattr(value, "nanos", 0) or 0
    return float(seconds) + float(nanos) / 1e9
