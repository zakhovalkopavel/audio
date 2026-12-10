from __future__ import annotations

"""
Modal ASR — one container class (image) per model.

Deploy all:     make asr-deploy
Deploy one:     make asr-deploy MODEL=whisper-large-v3

Requires MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in .env.
"""

import os
from pathlib import Path
from typing import Any, Iterator


APP_NAME = os.environ.get("ASR_MODAL_APP", "audio-asr")
GPU = os.environ.get("ASR_MODAL_GPU", "T4")


def _modal_available() -> bool:
    try:
        import modal  # noqa: F401

        return True
    except ImportError:
        return False


def remote_transcribe(
    audio_path: Path,
    *,
    model_id: str,
    languages: list[str] | None = None,
    autodetect: bool = True,
    dictionary: dict | None = None,
    must_chunk: bool = False,
    chunk_seconds: float | None = None,
    resume_after_sec: float = 0.0,
    start_index: int = 0,
    on_chunk_done: Any | None = None,
) -> Iterator[dict[str, Any]]:
    """
    Call the Modal class dedicated to this model id.

    When must_chunk is True (audio exceeds that model's request caps),
    upload/process time slices instead of the whole file in one call.
    resume_after_sec skips VAD fragments already covered by a checkpoint.
    on_chunk_done(end_sec) runs after each finished VAD fragment (for append/flush).
    """
    if not _modal_available():
        raise RuntimeError(
            "ASR_RUNTIME=modal requires the `modal` package in this image. "
            "Rebuild with: make restart "
            "(MODAL_VERSION in .env). Or choose runtime local."
        )

    token_id = os.environ.get("MODAL_TOKEN_ID", "").strip()
    token_secret = os.environ.get("MODAL_TOKEN_SECRET", "").strip()
    if not token_id or not token_secret:
        raise RuntimeError(
            "Modal credentials missing. Set MODAL_TOKEN_ID and "
            "MODAL_TOKEN_SECRET in .env, then: make asr-deploy"
        )

    from app.asr.limits import probe_wav, write_wav_slice
    from app.asr.registry import MODELS
    from app.asr.vad_chunks import plan_vad_chunks

    spec = MODELS.get(model_id)
    if spec is None or not spec.modal_cls:
        raise RuntimeError(
            f"Model {model_id!r} has no Modal container. "
            "Use ASR_RUNTIME=local or pick a Modal-capable model."
        )

    Cls = _resolve_modal_cls(spec.modal_cls, model_id=model_id)
    service = Cls()

    if not must_chunk:
        if resume_after_sec > 0:
            print(
                f"Checkpoint resume_after={resume_after_sec:.1f}s ignored for "
                f"single-transfer Modal call ({model_id}); re-running full file.",
                flush=True,
            )
        payloads = service.transcribe.remote(
            audio_bytes=audio_path.read_bytes(),
            filename=audio_path.name,
            languages=languages,
            autodetect=autodetect,
            dictionary=dictionary or {},
        )
        index = start_index
        last_end = resume_after_sec
        for payload in payloads:
            index += 1
            last_end = max(last_end, float(payload.get("end") or 0.0))
            yield {**payload, "index": index}
        if on_chunk_done is not None:
            on_chunk_done(last_end)
        return

    probe = probe_wav(audio_path)
    window = chunk_seconds or spec.audio_limits.prefer_chunk_seconds or 30.0
    # Cut on silence between phrases (variable length), not fixed clock slices
    ranges = plan_vad_chunks(audio_path, max_chunk_sec=window)
    skipped = sum(1 for _s, end in ranges if end <= resume_after_sec + 1e-3)
    print(
        f"Modal transfer VAD-chunked for {model_id}: "
        f"{len(ranges)} speech fragment(s), each ≤~{window:g}s "
        f"(audio {probe.duration_sec:.1f}s; split on pauses"
        + (
            f"; resuming after {resume_after_sec:.1f}s — skip {skipped}"
            if resume_after_sec > 0
            else ""
        )
        + ")",
        flush=True,
    )

    import tempfile

    index = start_index
    with tempfile.TemporaryDirectory() as tmp:
        for i, (start, end) in enumerate(ranges):
            if end <= resume_after_sec + 1e-3:
                continue
            slice_path = Path(tmp) / f"slice_{i:04d}.wav"
            write_wav_slice(audio_path, slice_path, start_sec=start, end_sec=end)
            payloads = service.transcribe.remote(
                audio_bytes=slice_path.read_bytes(),
                filename=slice_path.name,
                languages=languages,
                autodetect=autodetect,
                dictionary=dictionary or {},
            )
            for payload in payloads:
                index += 1
                yield {
                    **payload,
                    "index": index,
                    "start": float(payload["start"]) + start,
                    "end": float(payload["end"]) + start,
                }
            if on_chunk_done is not None:
                on_chunk_done(float(end))


def _hydrate_modal_cls(class_name: str):
    """from_name is lazy — force hydrate so missing apps raise here."""
    import modal

    cls = modal.Cls.from_name(APP_NAME, class_name)
    cls.hydrate()
    return cls


def _resolve_modal_cls(class_name: str, *, model_id: str):
    """Look up Modal class; if missing, deploy the app then retry."""
    try:
        return _hydrate_modal_cls(class_name)
    except Exception as first_exc:  # noqa: BLE001
        print(
            f"Modal image {APP_NAME}/{class_name} not deployed "
            f"({first_exc}). Deploying now…",
            flush=True,
        )
        from app.asr.deploy import deploy_modal_app

        code = deploy_modal_app(model_id=model_id)
        if code != 0:
            raise RuntimeError(
                f"Auto-deploy of Modal app {APP_NAME!r} failed (exit {code}). "
                f"Fix MODAL_TOKEN_* / network, or run: make asr-deploy MODEL={model_id}"
            ) from first_exc
        try:
            return _hydrate_modal_cls(class_name)
        except Exception as second_exc:  # noqa: BLE001
            raise RuntimeError(
                f"Modal app {APP_NAME!r} / {class_name} still missing after deploy. "
                f"({second_exc})"
            ) from second_exc


def _segment_dicts(segs) -> list[dict]:
    return [
        {
            "index": s.index,
            "start": s.start,
            "end": s.end,
            "text": s.text,
            "language": s.language,
            "language_probability": s.language_probability,
            "avg_logprob": s.avg_logprob,
            "no_speech_prob": s.no_speech_prob,
            "compression_ratio": s.compression_ratio,
            "temperature": s.temperature,
        }
        for s in segs
    ]


def _run_worker(
    model_id: str,
    audio_bytes: bytes,
    filename: str,
    languages: list[str] | None,
    autodetect: bool,
    dictionary: dict | None,
) -> list[dict]:
    import tempfile
    from pathlib import Path as P

    from app.asr.backend import _load_worker
    from app.asr.registry import MODELS

    spec = MODELS[model_id]
    if not spec.implemented:
        raise NotImplementedError(
            f"{spec.display_name} ({spec.id}) is deployed on Modal as a placeholder "
            "but the worker is not wired yet. Pick whisper-large-v3 or leave model=auto."
        )
    worker = _load_worker(spec)
    with tempfile.TemporaryDirectory() as tmp:
        path = P(tmp) / (filename or "audio.wav")
        path.write_bytes(audio_bytes)
        segs = list(
            worker.iter_segments(
                path,
                languages=languages,
                autodetect=autodetect,
                dictionary=dictionary or {},
            )
        )
    return _segment_dicts(segs)


# --- Modal app: one class / image per model ---

try:
    import modal

    app = modal.App(APP_NAME)

    whisper_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg")
        .pip_install("faster-whisper", "torch", "numpy")
        .add_local_python_source("app")
    )

    _qwen_asr_ver = os.environ.get("QWEN_ASR_VERSION", "").strip()
    _qwen_asr_pkg = (
        f"qwen-asr=={_qwen_asr_ver}" if _qwen_asr_ver else "qwen-asr"
    )
    qwen_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg")
        .pip_install(
            _qwen_asr_pkg,
            "torch",
            "torchaudio",
            "transformers",
            "accelerate",
            "numpy",
            "soundfile",
        )
        .env(
            {
                "QWEN_ASR_MODEL": os.environ.get(
                    "QWEN_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B"
                ),
                "QWEN_ALIGNER_MODEL": os.environ.get(
                    "QWEN_ALIGNER_MODEL", "Qwen/Qwen3-ForcedAligner-0.6B"
                ),
                "QWEN_MAX_NEW_TOKENS": os.environ.get(
                    "QWEN_MAX_NEW_TOKENS", "2048"
                ),
                "DEVICE": "cuda",
            }
        )
        .add_local_python_source("app")
    )

    granite_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg")
        .pip_install("torch", "transformers", "accelerate", "numpy", "soundfile")
        .add_local_python_source("app")
    )

    cohere_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg")
        .pip_install("cohere", "numpy", "soundfile")
        .add_local_python_source("app")
    )

    @app.cls(gpu=GPU, image=whisper_image, timeout=60 * 60)
    class WhisperLargeV3:
        """Dedicated Whisper large-v3 Modal container."""

        @modal.enter()
        def setup(self) -> None:
            self.model_id = "whisper-large-v3"

        @modal.method()
        def transcribe(
            self,
            audio_bytes: bytes,
            filename: str,
            languages: list[str] | None = None,
            autodetect: bool = True,
            dictionary: dict | None = None,
        ) -> list[dict]:
            return _run_worker(
                self.model_id,
                audio_bytes,
                filename,
                languages,
                autodetect,
                dictionary,
            )

    @app.cls(gpu=GPU, image=qwen_image, timeout=60 * 60)
    class Qwen3Asr17b:
        """Dedicated Qwen3-ASR 1.7B Modal container."""

        @modal.enter()
        def setup(self) -> None:
            self.model_id = "qwen3-asr-1.7b"
            # Warm weights into GPU memory on container start
            from app.asr.workers.qwen3 import get_qwen_model

            get_qwen_model()

        @modal.method()
        def transcribe(
            self,
            audio_bytes: bytes,
            filename: str,
            languages: list[str] | None = None,
            autodetect: bool = True,
            dictionary: dict | None = None,
        ) -> list[dict]:
            return _run_worker(
                self.model_id,
                audio_bytes,
                filename,
                languages,
                autodetect,
                dictionary,
            )

    @app.cls(gpu=GPU, image=granite_image, timeout=60 * 60)
    class GraniteSpeech502b:
        """Dedicated Granite Speech 5.0 2B Modal container."""

        @modal.enter()
        def setup(self) -> None:
            self.model_id = "granite-speech-5.0-2b"

        @modal.method()
        def transcribe(
            self,
            audio_bytes: bytes,
            filename: str,
            languages: list[str] | None = None,
            autodetect: bool = True,
            dictionary: dict | None = None,
        ) -> list[dict]:
            return _run_worker(
                self.model_id,
                audio_bytes,
                filename,
                languages,
                autodetect,
                dictionary,
            )

    @app.cls(gpu=GPU, image=cohere_image, timeout=60 * 60)
    class CohereTranscribe2:
        """Dedicated Cohere Transcribe 2 Modal container."""

        @modal.enter()
        def setup(self) -> None:
            self.model_id = "cohere-transcribe-2"

        @modal.method()
        def transcribe(
            self,
            audio_bytes: bytes,
            filename: str,
            languages: list[str] | None = None,
            autodetect: bool = True,
            dictionary: dict | None = None,
        ) -> list[dict]:
            return _run_worker(
                self.model_id,
                audio_bytes,
                filename,
                languages,
                autodetect,
                dictionary,
            )

except ImportError:
    app = None  # type: ignore[assignment]
