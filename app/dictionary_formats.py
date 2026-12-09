from __future__ import annotations

import json
import os
from pathlib import Path

from app.asr.registry import MODELS, ModelSpec
from app.dictionary import (
    build_hotwords,
    build_initial_prompt,
    load_dictionary,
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
    """Build per-model dictionary files from a shared source dump."""
    if max_phrases is None:
        try:
            max_phrases = int(os.environ.get("DICTIONARY_MAX_PHRASES", "200"))
        except ValueError:
            max_phrases = 200

    out_dir = output_dir or dictionaries_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_dictionary(source_path)
    phrases = phrases_from_terms(items, max_phrases=max_phrases)

    written: list[Path] = []
    for spec in MODELS.values():
        if not spec.dict_filename:
            continue
        path = out_dir / spec.dict_filename
        payload = _payload_for_spec(spec, phrases, source_path.name, max_phrases)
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
    Cohere (format none) ignores vocabulary — returns empty phrases and logs.
    """
    if path is None or not path.is_file():
        payload = _payload_for_spec(spec, [], "none", 0)
        if spec.dict_format == "none":
            print(
                f"Dictionary ignored for {spec.id} (no custom vocabulary support)",
                flush=True,
            )
        return payload

    # Already the right per-model cache
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        data = {}

    if data.get("format") == spec.dict_format and data.get("model") == spec.id:
        if spec.dict_format == "none":
            print(
                f"Dictionary ignored for {spec.id} (no custom vocabulary support)",
                flush=True,
            )
        return data

    # Shared phrases, source dump, or text → convert for this model
    if path.suffix.lower() != ".json":
        items = load_dictionary(path)
        phrases = phrases_from_terms(items)
    elif "terms" in data:
        items = load_dictionary(path)
        phrases = phrases_from_terms(items)
    else:
        phrases = [
            str(p).strip()
            for p in (data.get("phrases") or data.get("keywords") or [])
            if str(p).strip()
        ]
        if not phrases:
            items = load_dictionary(path)
            phrases = phrases_from_terms(items)

    payload = _payload_for_spec(spec, phrases, path.name, len(phrases))
    if spec.dict_format == "none":
        print(
            f"Dictionary ignored for {spec.id} (no custom vocabulary support); "
            f"had {len(phrases)} phrases in {path.name}",
            flush=True,
        )
    else:
        print(
            f"Dictionary for {spec.id}: {len(phrases)} phrases from {path.name} "
            f"(format={spec.dict_format})",
            flush=True,
        )
    return payload


def _payload_for_spec(
    spec: ModelSpec,
    phrases: list[str],
    source_name: str,
    max_phrases: int,
) -> dict:
    base = {
        "version": 1,
        "model": spec.id,
        "format": spec.dict_format,
        "source_file": source_name,
        "phrase_count": len(phrases),
    }
    if spec.dict_format == "none":
        return {**base, "phrases": []}
    if spec.dict_format == "prompt_context":
        prompt = "Vocabulary: " + ", ".join(phrases) if phrases else ""
        return {**base, "prompt": prompt, "phrases": phrases}
    if spec.dict_format == "keywords":
        # Granite supports up to 2000
        caps = phrases[:2000]
        return {**base, "keywords": caps, "phrases": caps}
    if spec.dict_format == "whisper":
        return {
            **base,
            "initial_prompt": build_initial_prompt(phrases),
            "hotwords": build_hotwords(phrases),
            "phrases": phrases,
        }
    if spec.dict_format == "phrase_set":
        boost = float(os.environ.get("GOOGLE_PHRASE_BOOST", "15"))
        return {**base, "phrases": phrases, "boost": boost}
    return {**base, "phrases": phrases}
