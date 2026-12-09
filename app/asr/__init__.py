"""ASR model registry and local/Modal backends."""

from app.asr.registry import (
    ModelSpec,
    language_catalog,
    parse_languages,
    resolve_model,
    select_model,
)

__all__ = [
    "ModelSpec",
    "language_catalog",
    "parse_languages",
    "resolve_model",
    "select_model",
]
