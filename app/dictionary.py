from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class DictTerm:
    term: str
    normalized: str | None = None
    count: int = 1
    variants: list[str] | None = None


def load_dictionary(path: Path) -> list[DictTerm]:
    """Load vocabulary from source JSON, resulting phrases JSON, or plain text."""
    if not path.is_file():
        raise FileNotFoundError(f"Dictionary not found: {path}")

    if path.suffix.lower() == ".json":
        return _load_json(path)
    return _load_text(path)


def load_phrases(path: Path) -> list[str]:
    """
    Load model-ready phrases from a resulting dictionary, or derive them
    from a source dictionary file.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Dictionary not found: {path}")

    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data.get("phrases"), list):
            return [str(p).strip() for p in data["phrases"] if str(p).strip()]
        return phrases_from_terms(load_dictionary(path))

    return phrases_from_terms(load_dictionary(path))


def load_terms(path: Path) -> list[str]:
    """Flat unique display terms (for Whisper prompts)."""
    return load_phrases(path)


def phrases_from_terms(
    items: list[DictTerm],
    *,
    max_phrases: int = 200,
) -> list[str]:
    """Canonical + normalized forms, ranked by occurrence count."""
    ranked = sorted(items, key=lambda t: t.count, reverse=True)
    phrases: list[str] = []
    seen: set[str] = set()
    for item in ranked:
        for form in (item.term, item.normalized):
            if not form:
                continue
            key = form.casefold()
            if key in seen:
                continue
            seen.add(key)
            phrases.append(form)
            if len(phrases) >= max_phrases:
                return phrases
    return phrases


def phrases_for_google(path: Path, *, max_phrases: int = 200) -> list[str]:
    return load_phrases(path)[:max_phrases]


def build_resulting_dictionary(
    source_path: Path,
    output_path: Path,
    *,
    max_phrases: int = 200,
) -> Path:
    """Build a model-ready phrases file from a dictionary source."""
    items = load_dictionary(source_path)
    phrases = phrases_from_terms(items, max_phrases=max_phrases)
    payload = {
        "version": 1,
        "source_file": source_path.name,
        "phrase_count": len(phrases),
        "phrases": phrases,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_path


# Whisper text context is 448 tokens; keep prompt + hotwords well under that.
WHISPER_PROMPT_MAX_CHARS = 280
WHISPER_HOTWORDS_MAX_CHARS = 160
WHISPER_HOTWORDS_MAX_TERMS = 24


def build_initial_prompt(
    terms: list[str],
    *,
    max_chars: int = WHISPER_PROMPT_MAX_CHARS,
) -> str:
    """Whisper initial_prompt biasing decoding toward domain terms."""
    if not terms:
        return ""

    header = (
        "This talk is about Japanese budo / martial arts. "
        "Prefer these spellings for technical terms: "
    )
    parts: list[str] = []
    length = len(header)
    for term in terms:
        piece = f"{term}, "
        if length + len(piece) > max_chars:
            break
        parts.append(term)
        length += len(piece)

    if not parts:
        return header.rstrip()
    return header + ", ".join(parts) + "."


def build_hotwords(
    terms: list[str],
    *,
    max_terms: int = WHISPER_HOTWORDS_MAX_TERMS,
    max_chars: int = WHISPER_HOTWORDS_MAX_CHARS,
) -> str:
    """Short space-separated hotwords for faster-whisper (shares 448-token ctx)."""
    parts: list[str] = []
    length = 0
    for term in terms[:max_terms]:
        term = (term or "").strip()
        if not term or " " in term:
            # Prefer single tokens for hotwords; skip multi-word phrases
            continue
        piece = term if not parts else f" {term}"
        if length + len(piece) > max_chars:
            break
        parts.append(term)
        length += len(piece)
    return " ".join(parts)


def _term_forms(item: DictTerm) -> list[str]:
    forms = [item.term]
    if item.normalized:
        forms.append(item.normalized)
    if item.variants:
        forms.extend(item.variants)
    return forms


def _load_json(path: Path) -> list[DictTerm]:
    data = json.loads(path.read_text(encoding="utf-8"))

    # Resulting dictionary shape
    if isinstance(data.get("phrases"), list):
        return [
            DictTerm(term=str(p), normalized=str(p).casefold(), count=1)
            for p in data["phrases"]
            if str(p).strip()
        ]

    raw_terms = data.get("terms")
    if not isinstance(raw_terms, list):
        raise ValueError(
            f"JSON dictionary missing 'terms' or 'phrases' array: {path}"
        )

    items: list[DictTerm] = []
    for entry in raw_terms:
        if not isinstance(entry, dict) or not entry.get("term"):
            continue
        variants = entry.get("variants") or []
        variant_forms = []
        for v in variants:
            if isinstance(v, dict) and v.get("form"):
                variant_forms.append(str(v["form"]))
            elif isinstance(v, str):
                variant_forms.append(v)
        items.append(
            DictTerm(
                term=str(entry["term"]),
                normalized=(
                    str(entry["normalized"]) if entry.get("normalized") else None
                ),
                count=int(entry.get("count") or 1),
                variants=variant_forms or None,
            )
        )
    items.sort(key=lambda t: t.count, reverse=True)
    return items


def _load_text(path: Path) -> list[DictTerm]:
    items: list[DictTerm] = []
    seen: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        term = line.split("#", 1)[0].split("—", 1)[0].split(",", 1)[0].strip()
        if not term:
            continue
        key = term.casefold()
        if key in seen:
            continue
        seen.add(key)
        items.append(DictTerm(term=term, normalized=term.casefold(), count=1))
    return items
