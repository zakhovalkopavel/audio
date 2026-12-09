from __future__ import annotations

"""Per-unit text language identification for translate (when stats lack language)."""

from functools import lru_cache


# Map langid ISO codes we care about; unknown → fallback
_SUPPORTED = frozenset({"en", "fr", "ru", "uk", "ja", "de", "es", "it", "pt", "zh"})


@lru_cache(maxsize=1)
def _classifier():
    import langid

    # Restrict to languages we can map into NLLB reasonably
    langid.set_languages(list(_SUPPORTED))
    return langid


def detect_language(text: str, *, fallback: str = "en") -> str:
    """Return ISO 639-1 code for a text unit."""
    cleaned = (text or "").strip()
    if not cleaned:
        return fallback
    try:
        clf = _classifier()
        code, _prob = clf.classify(cleaned)
        code = (code or fallback).lower().split("-")[0]
        return code if code in _SUPPORTED else fallback
    except Exception:
        return fallback
