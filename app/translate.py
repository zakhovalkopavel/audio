from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from app.asr.registry import DEFAULT_TRANSLATE_TO, parse_languages
from app.term_protect import load_protect_phrases, protect_terms, restore_terms

# Whisper ISO codes → NLLB codes for languages we care about
WHISPER_TO_NLLB = {
    "en": "eng_Latn",
    "fr": "fra_Latn",
    "ru": "rus_Cyrl",
    "uk": "ukr_Cyrl",
    "ja": "jpn_Jpan",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "zh": "zho_Hans",
}

NLLB_TO_SHORT = {v: k for k, v in WHISPER_TO_NLLB.items()}

# Capability set for subtitle targets (NLLB-backed)
NLLB_TARGET_CHOICES = ("en", "fr", "ru", "uk")


def resolve_translate_to(raw: str | list[str] | None = None) -> list[str]:
    """Resolve subtitle target languages for this run."""
    if isinstance(raw, list):
        codes = [c.lower().split("-")[0] for c in raw if c]
    else:
        codes = parse_languages(raw) if raw is not None else []
        if not codes:
            codes = parse_languages(os.environ.get("TRANSLATE_TO")) or list(
                DEFAULT_TRANSLATE_TO
            )
    allowed = set(NLLB_TARGET_CHOICES)
    out: list[str] = []
    seen: set[str] = set()
    for code in codes:
        if code in allowed and code not in seen:
            seen.add(code)
            out.append(code)
    return out or list(DEFAULT_TRANSLATE_TO)


@lru_cache(maxsize=1)
def _load_nllb():
    model_id = os.environ.get("NLLB_MODEL", "facebook/nllb-200-distilled-600M")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    model.eval()
    device = os.environ.get("DEVICE", "cpu")
    model.to(device)
    return tokenizer, model, device


def to_nllb_code(lang: str) -> str:
    lang = (lang or "en").lower().split("-")[0]
    if lang in WHISPER_TO_NLLB:
        return WHISPER_TO_NLLB[lang]
    if lang in NLLB_TO_SHORT:
        return lang
    return WHISPER_TO_NLLB["en"]


def normalize_source_lang(source_lang: str) -> str:
    short = (source_lang or "en").lower().split("-")[0]
    if short in WHISPER_TO_NLLB:
        return short
    return NLLB_TO_SHORT.get(to_nllb_code(source_lang), "en")


def translate_texts(
    texts: list[str],
    source_lang: str,
    target_lang: str,
    *,
    batch_size: int = 8,
    protect_phrases: list[str] | None = None,
) -> list[str]:
    if source_lang == target_lang:
        return list(texts)

    src = to_nllb_code(source_lang)
    tgt = to_nllb_code(target_lang)
    if src == tgt:
        return list(texts)

    phrases = protect_phrases or []
    protected_batch: list[str] = []
    maps: list[dict[str, str]] = []
    for text in texts:
        protected, mapping = protect_terms(text, phrases)
        protected_batch.append(protected)
        maps.append(mapping)

    tokenizer, model, device = _load_nllb()
    tokenizer.src_lang = src

    outputs: list[str] = []
    forced_bos = tokenizer.convert_tokens_to_ids(tgt)

    for i in range(0, len(protected_batch), batch_size):
        batch = protected_batch[i : i + batch_size]
        batch_maps = maps[i : i + batch_size]
        encoded = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                forced_bos_token_id=forced_bos,
                max_new_tokens=256,
                num_beams=4,
            )
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for text, mapping in zip(decoded, batch_maps):
            outputs.append(restore_terms(text, mapping))

    return outputs


def translate_segment_to_targets(
    text: str,
    source_lang: str,
    targets: list[str],
    *,
    dictionary: Path | None = None,
    protect_phrases: list[str] | None = None,
) -> dict[str, str]:
    """Translate one segment into the selected subtitle target languages."""
    short_src = normalize_source_lang(source_lang)
    phrases = protect_phrases
    if phrases is None and dictionary is not None:
        phrases = load_protect_phrases(dictionary)
    phrases = phrases or []

    result: dict[str, str] = {}
    for lang in targets:
        if lang == short_src:
            result[lang] = text
        else:
            result[lang] = translate_texts(
                [text],
                short_src,
                lang,
                batch_size=1,
                protect_phrases=phrases,
            )[0]
    return result
