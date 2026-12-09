from __future__ import annotations

"""
Modal ASR skeleton.

Deploy with:  make asr-deploy   (or: modal deploy -m app.asr.modal_app)
Requires MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in the environment (.env).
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
) -> Iterator[dict[str, Any]]:
    """
    Call the Modal ASR class for the given model id.
    """
    if not _modal_available():
        raise RuntimeError(
            "ASR_RUNTIME=modal requires the `modal` package. "
            "Install it and set MODAL_TOKEN_ID / MODAL_TOKEN_SECRET, "
            "or set ASR_RUNTIME=local."
        )

    token_id = os.environ.get("MODAL_TOKEN_ID", "").strip()
    token_secret = os.environ.get("MODAL_TOKEN_SECRET", "").strip()
    if not token_id or not token_secret:
        raise RuntimeError(
            "Modal credentials missing. Set MODAL_TOKEN_ID and "
            "MODAL_TOKEN_SECRET in .env"
        )

    import modal

    try:
        AsrService = modal.Cls.from_name(APP_NAME, "AsrService")
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Modal app {APP_NAME!r} / AsrService not found. "
            f"Deploy with: make asr-deploy ({exc})"
        ) from exc

    audio_bytes = audio_path.read_bytes()
    service = AsrService()
    payloads = service.transcribe.remote(
        audio_bytes=audio_bytes,
        filename=audio_path.name,
        model_id=model_id,
        languages=languages,
        autodetect=autodetect,
        dictionary=dictionary or {},
    )
    yield from payloads


# --- Modal app definition (only evaluated when Modal imports this module) ---

try:
    import modal

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg")
        .pip_install(
            "faster-whisper",
            "torch",
            "numpy",
        )
        .add_local_python_source("app")
    )

    app = modal.App(APP_NAME)

    @app.cls(gpu=GPU, image=image, timeout=60 * 60)
    class AsrService:
        @modal.enter()
        def setup(self) -> None:
            self._ready = True

        @modal.method()
        def transcribe(
            self,
            audio_bytes: bytes,
            filename: str,
            model_id: str,
            languages: list[str] | None = None,
            autodetect: bool = True,
            dictionary: dict | None = None,
        ) -> list[dict]:
            import tempfile
            from pathlib import Path as P

            from app.asr.backend import _load_worker
            from app.asr.registry import MODELS

            spec = MODELS.get(model_id)
            if spec is None:
                raise ValueError(f"Unknown model_id: {model_id}")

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

except ImportError:
    app = None  # type: ignore[assignment]
