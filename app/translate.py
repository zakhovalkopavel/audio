from __future__ import annotations

import os
from functools import lru_cache

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Whisper ISO codes → NLLB codes for languages we care about
WHISPER_TO_NLLB = {
    "en": "eng_Latn",
    "fr": "fra_Latn",
    "ru": "rus_Cyrl",
}

NLLB_TO_SHORT = {
    "eng_Latn": "en",
    "fra_Latn": "fr",
    "rus_Cyrl": "ru",
}

TARGET_LANGS = ("en", "fr", "ru")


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
    if short in TARGET_LANGS:
        return short
    return NLLB_TO_SHORT.get(to_nllb_code(source_lang), "en")


def translate_texts(
    texts: list[str],
    source_lang: str,
    target_lang: str,
    *,
    batch_size: int = 8,
) -> list[str]:
    if source_lang == target_lang:
        return list(texts)

    src = to_nllb_code(source_lang)
    tgt = to_nllb_code(target_lang)
    if src == tgt:
        return list(texts)

    tokenizer, model, device = _load_nllb()
    tokenizer.src_lang = src

    outputs: list[str] = []
    forced_bos = tokenizer.convert_tokens_to_ids(tgt)

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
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
        outputs.extend(decoded)

    return outputs


def translate_segment_to_all(text: str, source_lang: str) -> dict[str, str]:
    """Translate one segment immediately into EN/FR/RU (source kept as-is)."""
    short_src = normalize_source_lang(source_lang)
    result: dict[str, str] = {}
    for lang in TARGET_LANGS:
        if lang == short_src:
            result[lang] = text
        else:
            result[lang] = translate_texts([text], short_src, lang, batch_size=1)[0]
    return result
