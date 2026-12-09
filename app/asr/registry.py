from __future__ import annotations

import os
from dataclasses import dataclass


# Official language sets (ISO 639-1)
COHERE_LANGS = frozenset(
    "en fr de it es pt el nl pl zh ja ko vi ar".split()
)
QWEN3_LANGS = frozenset(
    "zh en yue ar de fr es pt id it ko ru th vi ja tr hi ms nl sv da fi pl "
    "cs fil fa el hu mk ro".split()
)
GRANITE_LANGS = frozenset("en fr de es pt ja".split())
# Whisper large-v3 — broad multilingual set used by the project
WHISPER_LANGS = frozenset(
    "en zh de es ru ko fr ja pt tr pl nl ar sv it id hi fi vi he uk el ms "
    "cs ro da hu ta no th ur hr bg lt la mi ml cy sk te fa lv bn sr az sl "
    "kn et mk br eu is hy ne mn bs kk sq sw gl mr pa hy as tt mt sq my tl "
    "yi so af oc ka be tg sd gu am yi lo uz fo ht ps tk nn mt sa lb yo "
    "su".split()
)
GOOGLE_LANGS = WHISPER_LANGS  # practical overlap for later comparison

DEFAULT_ASR_LANGUAGES = ("en", "fr", "ru", "uk", "ja")
DEFAULT_TRANSLATE_TO = ("en", "fr", "ru")
DEFAULT_PRIORITY = (
    "cohere-transcribe-2",
    "qwen3-asr-1.7b",
    "granite-speech-5.0-2b",
    "whisper-large-v3",
)


@dataclass(frozen=True)
class ModelSpec:
    id: str
    display_name: str
    languages: frozenset[str]
    dict_format: str  # none | prompt_context | keywords | whisper | phrase_set
    dict_filename: str
    multilingual_lid: bool
    worker: str  # module key under app.asr.workers
    implemented: bool = True


MODELS: dict[str, ModelSpec] = {
    "cohere-transcribe-2": ModelSpec(
        id="cohere-transcribe-2",
        display_name="Cohere Transcribe 2",
        languages=COHERE_LANGS,
        dict_format="none",
        dict_filename="cohere_transcribe_2.json",
        multilingual_lid=True,
        worker="cohere",
        implemented=False,  # stub worker
    ),
    "qwen3-asr-1.7b": ModelSpec(
        id="qwen3-asr-1.7b",
        display_name="Qwen3-ASR 1.7B",
        languages=QWEN3_LANGS,
        dict_format="prompt_context",
        dict_filename="qwen3_asr.json",
        multilingual_lid=True,
        worker="qwen3",
        implemented=False,  # stub worker
    ),
    "granite-speech-5.0-2b": ModelSpec(
        id="granite-speech-5.0-2b",
        display_name="IBM Granite Speech 5.0 2B",
        languages=GRANITE_LANGS,
        dict_format="keywords",
        dict_filename="granite_speech.json",
        multilingual_lid=False,
        worker="granite",
        implemented=False,  # stub worker
    ),
    "whisper-large-v3": ModelSpec(
        id="whisper-large-v3",
        display_name="Whisper large-v3",
        languages=WHISPER_LANGS,
        dict_format="whisper",
        dict_filename="whisper.json",
        multilingual_lid=True,
        worker="whisper",
        implemented=True,
    ),
    "google-stt": ModelSpec(
        id="google-stt",
        display_name="Google Cloud Speech-to-Text",
        languages=GOOGLE_LANGS,
        dict_format="phrase_set",
        dict_filename="google_stt.json",
        multilingual_lid=True,
        worker="google",
        implemented=True,
    ),
}


def parse_languages(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    out: list[str] = []
    seen: set[str] = set()
    for part in raw.replace(";", ",").split(","):
        code = part.strip().lower().split("-")[0]
        if not code or code in seen:
            continue
        seen.add(code)
        out.append(code)
    return out


def priority_ids() -> list[str]:
    raw = os.environ.get("ASR_PRIORITY", ",".join(DEFAULT_PRIORITY))
    ids = [p.strip() for p in raw.split(",") if p.strip()]
    return ids or list(DEFAULT_PRIORITY)


def language_catalog() -> list[str]:
    codes: set[str] = set()
    for spec in MODELS.values():
        if spec.id == "google-stt":
            continue  # comparison-only for now
        codes |= set(spec.languages)
    return sorted(codes)


def missing_languages(spec: ModelSpec, required: list[str]) -> list[str]:
    return [c for c in required if c not in spec.languages]


def eligible_models(
    *,
    languages: list[str] | None,
    autodetect: bool,
    include_google: bool = False,
) -> list[tuple[ModelSpec, str]]:
    """
    Return (spec, note) in priority order.
    note is empty if eligible, otherwise skip reason.
    """
    results: list[tuple[ModelSpec, str]] = []
    for mid in priority_ids():
        if mid == "google-stt" and not include_google:
            continue
        spec = MODELS.get(mid)
        if spec is None:
            results.append(
                (
                    ModelSpec(
                        id=mid,
                        display_name=mid,
                        languages=frozenset(),
                        dict_format="none",
                        dict_filename="",
                        multilingual_lid=False,
                        worker="",
                        implemented=False,
                    ),
                    "unknown model id",
                )
            )
            continue
        if not spec.implemented:
            results.append((spec, "worker stub (not implemented yet)"))
            continue
        if autodetect or not languages:
            if not spec.multilingual_lid and not languages:
                results.append((spec, "no LID / needs explicit languages"))
            else:
                results.append((spec, ""))
            continue
        missing = missing_languages(spec, languages)
        if missing:
            results.append((spec, f"missing {','.join(missing)}"))
        else:
            results.append((spec, ""))
    return results


def select_model(
    *,
    languages: list[str] | None,
    autodetect: bool,
    forced_id: str | None = None,
    include_google: bool = False,
) -> tuple[ModelSpec, list[str]]:
    """
    Pick first eligible model. Returns (spec, skip_log_lines).
    """
    log: list[str] = []
    if forced_id and forced_id != "auto":
        spec = MODELS.get(forced_id)
        if spec is None:
            raise ValueError(f"Unknown ASR model: {forced_id}")
        if not autodetect and languages:
            missing = missing_languages(spec, languages)
            if missing:
                raise ValueError(
                    f"Model {forced_id} missing languages: {','.join(missing)}"
                )
        return spec, log

    for spec, reason in eligible_models(
        languages=languages,
        autodetect=autodetect,
        include_google=include_google,
    ):
        if reason:
            log.append(f"skipped {spec.id}: {reason}")
            continue
        log.append(f"selected {spec.id}")
        return spec, log

    raise ValueError(
        "No eligible ASR model for the requested languages. "
        "Narrow ASR languages or use Whisper large-v3."
    )


def resolve_model(
    *,
    languages: list[str] | None = None,
    autodetect: bool = False,
    model_id: str | None = None,
) -> tuple[ModelSpec, list[str]]:
    forced = (model_id or os.environ.get("ASR_MODEL", "auto")).strip().lower()
    return select_model(
        languages=languages,
        autodetect=autodetect,
        forced_id=forced,
    )
