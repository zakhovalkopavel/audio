from __future__ import annotations

import re
from pathlib import Path

from app.dictionary import load_phrases


def load_protect_phrases(path: Path | None) -> list[str]:
    if path is None or not path.is_file():
        return []
    phrases = load_phrases(path)
    # Longest first so multi-word terms win over substrings
    return sorted({p for p in phrases if p.strip()}, key=len, reverse=True)


def protect_terms(text: str, phrases: list[str]) -> tuple[str, dict[str, str]]:
    """
    Replace dictionary phrases with placeholders so MT leaves them intact.
    Returns (protected_text, placeholder -> canonical phrase).
    """
    if not text or not phrases:
        return text, {}

    mapping: dict[str, str] = {}
    out = text
    for i, phrase in enumerate(phrases):
        if not phrase:
            continue
        pattern = re.compile(re.escape(phrase), re.IGNORECASE)
        if not pattern.search(out):
            continue
        token = f"⟦T{i}⟧"
        mapping[token] = phrase
        out = pattern.sub(token, out)
    return out, mapping


def restore_terms(text: str, mapping: dict[str, str]) -> str:
    if not mapping:
        return text
    out = text
    for token, original in mapping.items():
        out = out.replace(token, original)
    return out
