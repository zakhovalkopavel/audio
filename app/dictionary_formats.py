from __future__ import annotations

import json
import os
from pathlib import Path

from app.asr.registry import MODELS, ModelSpec
from app.dictionary import (
    build_hotwords,
    build_initial_prompt,
    compute_count_quantiles,
    fit_phrases_for_model,
    load_dictionary,
    phrases_and_scores_from_terms,
    phrases_from_terms,
)


def dictionaries_dir() -> Path:
    return Path(os.environ.get("DICTIONARIES_DIR", "/dictionaries"))


def build_all_model_dictionaries(
    source_path: Path,
    *,
    output_dir: Path | None = None,
    max_phrases: int | None = None,
) -> list[Path]:
    """Build per-model dictionary cache files from a shared source dump."""
    from app.dictionary import parse_max_phrases

    if max_phrases is None:
        max_phrases = parse_max_phrases(os.environ.get("DICTIONARY_MAX_PHRASES"))

    out_dir = output_dir or dictionaries_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_dictionary(source_path)
    phrases, scores = phrases_and_scores_from_terms(
        items, max_phrases=max_phrases
    )
    quantiles = compute_count_quantiles(scores)

    written: list[Path] = []
    for spec in MODELS.values():
        if not spec.dict_filename:
            continue
        path = out_dir / spec.dict_filename
        payload = _payload_for_spec(
            spec,
            phrases,
            source_path.name,
            scores=scores,
            quantiles=quantiles,
        )
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        written.append(path)
    return written


def load_model_dictionary(
    spec: ModelSpec,
    path: Path | None,
) -> dict:
    """
    Convert a shared phrases / source dump into the selected model's payload.

    Shared lists stay complete; truncation to DictLimits happens here using
    occurrence scores + quantiles. Cohere (format none) ignores vocabulary.
    """
    if path is None or not path.is_file():
        payload = _payload_for_spec(spec, [], "none")
        if spec.dict_format == "none":
            print(
                f"Dictionary ignored for {spec.id} (no custom vocabulary support)",
                flush=True,
            )
        return payload

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        data = {}

    # Cached per-model file already fitted for this model
    if data.get("format") == spec.dict_format and data.get("model") == spec.id:
        if spec.dict_format == "none":
            print(
                f"Dictionary ignored for {spec.id} (no custom vocabulary support)",
                flush=True,
            )
        return data

    scores: dict[str, int] = {}
    quantiles: dict[str, float] = {}
    phrases: list[str] = []

    if path.suffix.lower() != ".json":
        items = load_dictionary(path)
        phrases, scores = phrases_and_scores_from_terms(items)
        quantiles = compute_count_quantiles(scores)
    elif "terms" in data:
        items = load_dictionary(path)
        phrases, scores = phrases_and_scores_from_terms(items)
        raw_q = (data.get("stats") or {}).get("count_quantiles") or {}
        if isinstance(raw_q, dict):
            for key, value in raw_q.items():
                try:
                    quantiles[str(key)] = float(value)
                except (TypeError, ValueError):
                    continue
        if not quantiles:
            quantiles = compute_count_quantiles(scores)
    else:
        raw_entries = data.get("entries")
        if isinstance(raw_entries, list) and raw_entries:
            phrases = []
            for entry in raw_entries:
                if not isinstance(entry, dict):
                    continue
                phrase = str(entry.get("phrase") or "").strip()
                if not phrase:
                    continue
                phrases.append(phrase)
                try:
                    scores[phrase] = int(entry.get("count") or 1)
                except (TypeError, ValueError):
                    scores[phrase] = 1
        else:
            phrases = [
                str(p).strip()
                for p in (data.get("phrases") or data.get("keywords") or [])
                if str(p).strip()
            ]
            raw_scores = data.get("scores") or {}
            if isinstance(raw_scores, dict):
                for key, value in raw_scores.items():
                    try:
                        scores[str(key)] = int(value)
                    except (TypeError, ValueError):
                        continue
        scoring = data.get("scoring") if isinstance(data.get("scoring"), dict) else {}
        raw_q = (
            scoring.get("count_quantiles")
            or data.get("count_quantiles")
            or {}
        )
        if isinstance(raw_q, dict):
            for key, value in raw_q.items():
                try:
                    quantiles[str(key)] = float(value)
                except (TypeError, ValueError):
                    continue
        if not phrases:
            items = load_dictionary(path)
            phrases, scores = phrases_and_scores_from_terms(items)
        if not quantiles:
            quantiles = compute_count_quantiles(scores or {p: 1 for p in phrases})

    payload = _payload_for_spec(
        spec,
        phrases,
        path.name,
        scores=scores,
        quantiles=quantiles,
    )
    if spec.dict_format == "none":
        print(
            f"Dictionary ignored for {spec.id} (no custom vocabulary support); "
            f"had {len(phrases)} phrases in {path.name}",
            flush=True,
        )
    else:
        fit = payload.get("fit") or {}
        print(
            f"Dictionary for {spec.id}: {fit.get('selected_count', len(phrases))}/"
            f"{fit.get('input_count', len(phrases))} phrases from {path.name} "
            f"(format={spec.dict_format}"
            + (
                f", quantile>={fit.get('quantile_key')}:"
                f"{fit.get('quantile_threshold')}"
                if fit.get("truncated")
                else ""
            )
            + (
                f", truncated drop={fit.get('dropped_count')}"
                if fit.get("truncated")
                else ""
            )
            + ")",
            flush=True,
        )
    return payload


def _payload_for_spec(
    spec: ModelSpec,
    phrases: list[str],
    source_name: str,
    *,
    scores: dict[str, int] | None = None,
    quantiles: dict[str, float] | None = None,
) -> dict:
    limits = spec.dict_limits
    fitted, fit_meta = fit_phrases_for_model(
        phrases,
        scores=scores,
        quantiles=quantiles,
        max_phrases=limits.max_phrases,
        max_chars=limits.max_prompt_chars,
        max_tokens=limits.max_prompt_tokens,
    )

    base = {
        "version": 1,
        "model": spec.id,
        "format": spec.dict_format,
        "source_file": source_name,
        "phrase_count": len(fitted),
        "fit": fit_meta,
    }
    if spec.dict_format == "none":
        return {**base, "phrases": []}
    if spec.dict_format == "prompt_context":
        prompt = "Vocabulary: " + ", ".join(fitted) if fitted else ""
        return {**base, "prompt": prompt, "phrases": fitted}
    if spec.dict_format == "keywords":
        return {**base, "keywords": fitted, "phrases": fitted}
    if spec.dict_format == "whisper":
        # Char/phrase budgets already applied; builders still guard absolute max
        return {
            **base,
            "initial_prompt": build_initial_prompt(fitted),
            "hotwords": build_hotwords(fitted),
            "phrases": fitted,
        }
    if spec.dict_format == "phrase_set":
        boost = float(os.environ.get("GOOGLE_PHRASE_BOOST", "15"))
        return {**base, "phrases": fitted, "boost": boost}
    return {**base, "phrases": fitted}
