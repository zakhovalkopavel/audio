from __future__ import annotations

import importlib
from pathlib import Path
from typing import Iterator

from app.asr.registry import ModelSpec, resolve_model
from app.device import resolve_runtime
from app.dictionary_formats import load_model_dictionary
from app.segments import Segment


WORKER_MODULES = {
    "whisper": "app.asr.workers.whisper",
    "qwen3": "app.asr.workers.qwen3",
    "granite": "app.asr.workers.granite",
    "cohere": "app.asr.workers.cohere",
    "google": "app.asr.workers.google",
}


def _load_worker(spec: ModelSpec):
    module_name = WORKER_MODULES.get(spec.worker)
    if not module_name:
        raise ValueError(f"No worker module for model {spec.id}")
    return importlib.import_module(module_name)


def iter_segments_local(
    audio_path: Path,
    *,
    spec: ModelSpec,
    languages: list[str] | None = None,
    autodetect: bool = True,
    dictionary_path: Path | None = None,
) -> Iterator[Segment]:
    worker = _load_worker(spec)
    dictionary = load_model_dictionary(spec, dictionary_path)
    yield from worker.iter_segments(
        audio_path,
        languages=languages,
        autodetect=autodetect,
        dictionary=dictionary,
    )


def iter_segments_modal(
    audio_path: Path,
    *,
    spec: ModelSpec,
    languages: list[str] | None = None,
    autodetect: bool = True,
    dictionary_path: Path | None = None,
) -> Iterator[Segment]:
    from app.asr.modal_app import remote_transcribe

    dictionary = load_model_dictionary(spec, dictionary_path)
    for payload in remote_transcribe(
        audio_path,
        model_id=spec.id,
        languages=languages,
        autodetect=autodetect,
        dictionary=dictionary,
    ):
        yield Segment(
            index=payload["index"],
            start=payload["start"],
            end=payload["end"],
            text=payload["text"],
            language=payload["language"],
            language_probability=payload.get("language_probability", 0.0),
            avg_logprob=payload.get("avg_logprob", 0.0),
            no_speech_prob=payload.get("no_speech_prob", 0.0),
            compression_ratio=payload.get("compression_ratio", 0.0),
            temperature=payload.get("temperature", 0.0),
        )


def iter_asr_segments(
    audio_path: Path,
    *,
    languages: list[str] | None = None,
    autodetect: bool = False,
    dictionary_path: Path | None = None,
    model_id: str | None = None,
    runtime: str | None = None,
) -> tuple[ModelSpec, str, list[str], Iterator[Segment]]:
    """
    Resolve model + runtime and return (spec, runtime, skip_log, segment_iterator).
    """
    spec, skip_log = resolve_model(
        languages=languages,
        autodetect=autodetect,
        model_id=model_id,
    )
    resolved = resolve_runtime(runtime)

    if resolved == "modal":
        iterator = iter_segments_modal(
            audio_path,
            spec=spec,
            languages=languages,
            autodetect=autodetect,
            dictionary_path=dictionary_path,
        )
    else:
        iterator = iter_segments_local(
            audio_path,
            spec=spec,
            languages=languages,
            autodetect=autodetect,
            dictionary_path=dictionary_path,
        )
    return spec, resolved, skip_log, iterator
