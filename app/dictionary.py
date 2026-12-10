from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

# Prefer romanized terms for ASR bias (skip pure kanji/kana-only entries).
_HAS_LATIN = re.compile(r"[A-Za-z]")

# Map macron / common diacritics so A–Z order treats ō as o, ū as u, etc.
_SORT_DIACRITICS = str.maketrans(
    {
        "ā": "a",
        "ē": "e",
        "ī": "i",
        "ō": "o",
        "ū": "u",
        "Ā": "a",
        "Ē": "e",
        "Ī": "i",
        "Ō": "o",
        "Ū": "u",
        "â": "a",
        "ê": "e",
        "î": "i",
        "ô": "o",
        "û": "u",
        "Â": "a",
        "Ê": "e",
        "Î": "i",
        "Ô": "o",
        "Û": "u",
    }
)


def _az_key(s: str) -> str:
    """Case-insensitive A–Z key with Hepburn macrons folded to base vowels."""
    return (s or "").casefold().translate(_SORT_DIACRITICS)


# Circumflex romanization (â/ô/û…) → Hepburn macron (ā/ō/ū…).
_CIRCUMFLEX_TO_MACRON = str.maketrans(
    {
        "â": "ā",
        "ê": "ē",
        "î": "ī",
        "ô": "ō",
        "û": "ū",
        "Â": "Ā",
        "Ê": "Ē",
        "Î": "Ī",
        "Ô": "Ō",
        "Û": "Ū",
    }
)


def _hepburn_form(s: str) -> str:
    """Normalize circumflex long vowels to Hepburn macrons."""
    return (s or "").translate(_CIRCUMFLEX_TO_MACRON)


def _display_form_rank(s: str) -> tuple[int, int, int]:
    """Higher is better: more macrons, then more diacritics, then longer."""
    macron_n = sum(1 for c in s if c in "āēīōūĀĒĪŌŪ")
    diacritic_n = sum(1 for c in s if ord(c) > 127)
    return (macron_n, diacritic_n, len(s))


def _prefer_display(a: str, b: str) -> str:
    """Pick the better Hepburn display form between two fold-equivalent phrases."""
    a2 = _hepburn_form(a)
    b2 = _hepburn_form(b)
    return a2 if _display_form_rank(a2) >= _display_form_rank(b2) else b2


def _word_count(s: str) -> int:
    return len((s or "").split())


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


# Always merged into shared phrases (may include multi-word names).
BUDO_EXTRA_PHRASES: tuple[str, ...] = (
    "Seiryūkai",
    "Kihon",
    "Omote",
    "Ura",
    "Kodokan",
    "Musō Gonnosuke Katsuyoshi",
    "Miyamoto",
    "Musashi",
    "Fukuoka",
    "Takaji",
    "Shimizu",
    "kendō",
    "koryū",
    "jōjutsu",
    "Kazari",
    "Gohon-no-midare",
    "denshō",
    # Weapons / basics (Hepburn: tantō, ōdachi; sutemi = 捨て身)
    "tantō",
    "ōdachi",
    "nodachi",
    "tenouchi",
    "kamae",
    "sutemi",
)

# Complete technique / school / kata phrases (never split).
SMR_WIKIPEDIA_PHRASES_FILE = "smr_wikipedia_phrases.json"
SMR_JO_KATA_PHRASES_FILE = "smr_jo_kata_phrases.json"
MUSO_SHINDEN_PHRASES_FILE = "muso_shinden_ryu_phrases.json"
SMR_COMPLETE_PHRASE_FILES = (
    SMR_WIKIPEDIA_PHRASES_FILE,
    SMR_JO_KATA_PHRASES_FILE,
    MUSO_SHINDEN_PHRASES_FILE,
)


def load_complete_phrases(path: Path) -> list[str]:
    """Load phrases that must stay intact (kata / ryūha names)."""
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("phrases") if isinstance(data, dict) else data
    if not isinstance(raw, list):
        return []
    return [str(p).strip() for p in raw if str(p).strip()]


def default_dictionaries_dir() -> Path:
    return Path(os.environ.get("DICTIONARIES_DIR", "dictionaries"))


def default_smr_phrases_path() -> Path:
    return default_dictionaries_dir() / SMR_WIKIPEDIA_PHRASES_FILE


def load_all_complete_phrases(
    *,
    output_dir: Path | None = None,
    extra_paths: list[Path] | None = None,
) -> list[str]:
    """Merge Wikipedia complete-phrase files (SMR / Jo kata / Musō Shinden)."""
    return [p for p, _origin in load_all_complete_phrase_entries(
        output_dir=output_dir, extra_paths=extra_paths
    )]


def load_all_complete_phrase_entries(
    *,
    output_dir: Path | None = None,
    extra_paths: list[Path] | None = None,
) -> list[tuple[str, str]]:
    """Like load_all_complete_phrases, but with origin label (filename stem)."""
    roots = []
    env_root = default_dictionaries_dir()
    roots.append(env_root)
    if output_dir is not None and output_dir not in roots:
        roots.append(output_dir)
    roots.append(Path("dictionaries"))

    paths: list[Path] = []
    for name in SMR_COMPLETE_PHRASE_FILES:
        for root in roots:
            candidate = root / name
            if candidate.is_file() and candidate not in paths:
                paths.append(candidate)
                break
    if extra_paths:
        for p in extra_paths:
            if p.is_file() and p not in paths:
                paths.append(p)

    merged: list[tuple[str, str]] = []
    seen: set[str] = set()
    for path in paths:
        origin = path.stem
        for phrase in load_complete_phrases(path):
            form = _hepburn_form((phrase or "").strip())
            if not form:
                continue
            key = _az_key(form)
            if key in seen:
                continue
            seen.add(key)
            merged.append((form, origin))
    return merged


def _split_unique_words(term: str) -> list[str]:
    """Split multi-word compounds; keep hyphenated tokens intact."""
    return [p for p in (term or "").split() if p.strip()]


def _keep_phrase(form: str) -> bool:
    """Drop kanji/kana-only strings (e.g. 清隆会); keep Hepburn / Latin forms."""
    return bool(form and _HAS_LATIN.search(form))


def parse_max_phrases(raw: str | int | None) -> int | None:
    """None / empty / 0 → no cap; otherwise positive int."""
    if raw is None:
        return None
    if isinstance(raw, int):
        return raw if raw > 0 else None
    text = str(raw).strip()
    if not text or text in {"0", "none", "unlimited", "-1"}:
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    return value if value > 0 else None


def phrases_from_terms(
    items: list[DictTerm],
    *,
    max_phrases: int | None = None,
    extra_phrases: list[str] | tuple[str, ...] | None = None,
    unique_words: bool = True,
) -> list[str]:
    """Build A–Z phrase list (see phrases_and_scores_from_terms)."""
    phrases, _scores = phrases_and_scores_from_terms(
        items,
        max_phrases=max_phrases,
        extra_phrases=extra_phrases,
        unique_words=unique_words,
    )
    return phrases


def phrases_and_scores_from_terms(
    items: list[DictTerm],
    *,
    max_phrases: int | None = None,
    extra_phrases: list[str] | tuple[str, ...] | None = None,
    unique_words: bool = True,
) -> tuple[list[str], dict[str, int]]:
    """Build phrase list + counts (see build_phrase_entries)."""
    entries = build_phrase_entries(
        items,
        max_phrases=max_phrases,
        extra_phrases=extra_phrases,
        unique_words=unique_words,
    )
    phrases = [e["phrase"] for e in entries]
    scores = {e["phrase"]: int(e["count"]) for e in entries}
    return phrases, scores


def build_phrase_entries(
    items: list[DictTerm],
    *,
    max_phrases: int | None = None,
    extra_phrases: list[str] | tuple[str, ...] | None = None,
    extra_origins: dict[str, str] | None = None,
    unique_words: bool = True,
) -> list[dict]:
    """
    Build A–Z phrase entries with clear count + origin.

    Each entry: {phrase, count, origin}
      - origin=source → count is occurrences in the source dump
      - origin=curated|… → Wikipedia / manual phrase; count is synthetic
        (max_source_count + 1) so model-fit prefers them

    Diacritic fold (_az_key) collapses Aikidō/Aikidô → one Hepburn form.
    Model-fit prefers single-word phrases over multi-word ones at equal count.
    """
    # az_key → (count, display_form)
    scores: dict[str, tuple[int, str]] = {}

    for item in items:
        form = (item.term or "").strip()
        if not form:
            continue
        tokens = _split_unique_words(form) if unique_words else [form]
        for token in tokens:
            token = _hepburn_form(token)
            if not _keep_phrase(token):
                continue
            key = _az_key(token)
            prev = scores.get(key)
            if prev is None:
                scores[key] = (item.count, token)
            else:
                # Max count (compounds may emit the same word many times);
                # fold diacritic duplicates into the better Hepburn form.
                scores[key] = (
                    max(int(prev[0]), int(item.count)),
                    _prefer_display(prev[1], token),
                )

    ranked = sorted(
        scores.values(),
        # Prefer higher count, then single-word over multi-word, then A–Z.
        key=lambda pair: (-pair[0], _word_count(pair[1]), _az_key(pair[1])),
    )
    entries: list[dict] = []
    seen: set[str] = set()
    for count, form in ranked:
        key = _az_key(form)
        if key in seen:
            continue
        seen.add(key)
        entries.append(
            {"phrase": form, "count": int(count), "origin": "source"}
        )
        if max_phrases is not None and len(entries) >= max_phrases:
            break

    max_src = max((e["count"] for e in entries), default=1)
    curated_base = int(max_src) + 1
    origins = extra_origins or {}
    # Lookup origins by folded key (extras may use circumflex / different case).
    origin_by_key = {_az_key(k): v for k, v in origins.items()}
    for extra in extra_phrases or ():
        form = _hepburn_form((extra or "").strip())
        if not form or not _keep_phrase(form):
            continue
        key = _az_key(form)
        # Single-word curated beats multi-word at the same synthetic tier.
        curated_count = curated_base + (1 if _word_count(form) == 1 else 0)
        if key in seen:
            # Already present (usually from source): keep/improve Hepburn form only.
            for entry in entries:
                if _az_key(str(entry["phrase"])) != key:
                    continue
                entry["phrase"] = _prefer_display(str(entry["phrase"]), form)
                break
            continue
        seen.add(key)
        entries.append(
            {
                "phrase": form,
                "count": curated_count,
                "origin": origin_by_key.get(
                    key, origins.get(extra, "curated")
                ),
            }
        )

    # Final order A–Z; fit_phrases_for_model applies single-word priority.
    entries.sort(key=lambda e: _az_key(str(e["phrase"])))
    return entries


def load_source_quantiles(source_path: Path) -> dict[str, float]:
    """Read count_quantiles from a source dump when present."""
    if not source_path.is_file() or source_path.suffix.lower() != ".json":
        return {}
    try:
        data = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    stats = data.get("stats") if isinstance(data, dict) else None
    if not isinstance(stats, dict):
        return {}
    raw = stats.get("count_quantiles") or {}
    out: dict[str, float] = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            try:
                out[str(key)] = float(value)
            except (TypeError, ValueError):
                continue
    return out


def compute_count_quantiles(scores: dict[str, int]) -> dict[str, float]:
    """Empirical quantiles over phrase occurrence counts."""
    if not scores:
        return {}
    values = sorted(int(v) for v in scores.values())
    n = len(values)

    def _at(p: float) -> float:
        if n == 1:
            return float(values[0])
        idx = min(n - 1, max(0, int(round((n - 1) * p))))
        return float(values[idx])

    return {
        "p25": _at(0.25),
        "p50": _at(0.50),
        "p75": _at(0.75),
        "p90": _at(0.90),
        "p95": _at(0.95),
        "p99": _at(0.99),
    }


def fit_phrases_for_model(
    phrases: list[str],
    *,
    scores: dict[str, int] | None = None,
    quantiles: dict[str, float] | None = None,
    max_phrases: int | None = None,
    max_chars: int | None = None,
    max_tokens: int | None = None,
    quantile_key: str | None = None,
) -> tuple[list[str], dict]:
    """
    Truncate phrases to a model budget using occurrence scores + quantiles.

    Prefer phrases at/above the chosen quantile (default p50 from env
    DICTIONARY_FIT_QUANTILE), then fill remaining budget with lower-count
    phrases by descending score. Returns (selected A–Z list, fit meta).
    """
    score_map = (
        {p: int(scores.get(p, 1)) for p in phrases}
        if scores
        else {p: 1 for p in phrases}
    )
    qmap = quantiles or compute_count_quantiles(score_map)
    qkey = (
        quantile_key
        or os.environ.get("DICTIONARY_FIT_QUANTILE", "p50")
        or "p50"
    ).strip().lower()
    threshold = float(qmap.get(qkey, 0.0) or 0.0)

    char_budget = max_chars
    if char_budget is None and max_tokens is not None:
        char_budget = int(max_tokens) * 4

    unlimited = (
        max_phrases is None and char_budget is None and max_tokens is None
    )
    if unlimited:
        ordered = sorted(phrases, key=_az_key)
        meta = {
            "input_count": len(phrases),
            "selected_count": len(ordered),
            "dropped_count": 0,
            "quantile_key": qkey,
            "quantile_threshold": threshold,
            "max_phrases": None,
            "max_chars": None,
            "max_tokens": None,
            "truncated": False,
        }
        return ordered, meta

    primary = [p for p in phrases if score_map.get(p, 1) >= threshold]
    secondary = [p for p in phrases if score_map.get(p, 1) < threshold]
    # Higher count first; within a count, prefer simple (1-word) over phrases.
    _fit_key = lambda p: (-score_map.get(p, 1), _word_count(p), _az_key(p))
    primary.sort(key=_fit_key)
    secondary.sort(key=_fit_key)

    selected: list[str] = []
    used_chars = 0

    def _can_add(phrase: str) -> bool:
        if max_phrases is not None and len(selected) >= max_phrases:
            return False
        extra = len(phrase) + (2 if selected else 0)
        if char_budget is not None and used_chars + extra > char_budget:
            return False
        return True

    def _add(phrase: str) -> bool:
        nonlocal used_chars
        if not _can_add(phrase):
            return False
        selected.append(phrase)
        used_chars += len(phrase) + (2 if len(selected) > 1 else 0)
        return True

    stop = False
    for phrase in primary + secondary:
        if not _add(phrase):
            # Phrase/count budget full, or this phrase does not fit char budget
            if max_phrases is not None and len(selected) >= max_phrases:
                stop = True
                break
            if char_budget is not None:
                # Skip oversized single phrase; try smaller later ones
                continue
            stop = True
            break
        if stop:
            break

    selected.sort(key=_az_key)
    meta = {
        "input_count": len(phrases),
        "selected_count": len(selected),
        "dropped_count": max(0, len(phrases) - len(selected)),
        "quantile_key": qkey,
        "quantile_threshold": threshold,
        "max_phrases": max_phrases,
        "max_chars": char_budget,
        "max_tokens": max_tokens,
        "truncated": len(selected) < len(phrases),
    }
    return selected, meta


def phrases_for_google(
    path: Path,
    *,
    max_phrases: int | None = None,
) -> list[str]:
    phrases = load_phrases(path)
    if max_phrases is None:
        return phrases
    return phrases[:max_phrases]


def build_resulting_dictionary(
    source_path: Path,
    output_path: Path,
    *,
    max_phrases: int | None = None,
    extra_phrases: list[str] | tuple[str, ...] | None = None,
    complete_phrases_path: Path | None = None,
) -> Path:
    """Build a model-ready phrases file from a dictionary source.

    Source compounds are split into unique words; `extra_phrases` and
    Wikipedia/SMR complete phrases are merged intact (not split).
    max_phrases=None keeps every source-derived term (no truncation).
    """
    items = load_dictionary(source_path)
    extras = (
        list(extra_phrases)
        if extra_phrases is not None
        else list(BUDO_EXTRA_PHRASES)
    )
    extra_complete = [complete_phrases_path] if complete_phrases_path else None
    complete_entries = load_all_complete_phrase_entries(
        output_dir=output_path.parent,
        extra_paths=extra_complete,
    )
    origin_map = {phrase: "curated" for phrase in extras}
    for phrase, origin in complete_entries:
        origin_map.setdefault(phrase, origin)
    merged_extras = list(
        dict.fromkeys([*extras, *[p for p, _o in complete_entries]])
    )
    entries = build_phrase_entries(
        items,
        max_phrases=max_phrases,
        extra_phrases=merged_extras,
        extra_origins=origin_map,
        unique_words=True,
    )
    phrases = [e["phrase"] for e in entries]
    scores = {e["phrase"]: int(e["count"]) for e in entries}
    quantiles = load_source_quantiles(source_path) or compute_count_quantiles(
        {e["phrase"]: int(e["count"]) for e in entries if e["origin"] == "source"}
        or scores
    )
    source_n = sum(1 for e in entries if e["origin"] == "source")
    curated_n = len(entries) - source_n
    max_src = max(
        (int(e["count"]) for e in entries if e["origin"] == "source"),
        default=0,
    )
    payload = {
        "version": 2,
        "source_file": source_path.name,
        "phrase_count": len(phrases),
        "scoring": {
            "unit": "occurrence_count",
            "description": (
                "count = how many times the term appeared in the source dump "
                f"({source_path.name}); diacritic variants "
                "(Aikidō/Aikidô) are folded to one Hepburn form (max count). "
                "Curated / Wikipedia phrases use a synthetic "
                f"count of max_source_count+1 "
                f"(here {max_src + 1}; +1 more for single-word) so model-fit "
                "keeps them when truncating. At equal count, single-word terms "
                "outrank multi-word phrases."
            ),
            "source_phrase_count": source_n,
            "curated_phrase_count": curated_n,
            "max_source_count": max_src,
            "count_quantiles": quantiles,
            "quantile_note": (
                "Quantiles are over source occurrence counts only "
                "(used by DICTIONARY_FIT_QUANTILE at ASR time)."
            ),
        },
        "phrases": phrases,
        "entries": entries,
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
