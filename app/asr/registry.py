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
class AudioLimits:
    """
    Per-request / inference limits for a model.

    max_request_seconds / max_request_bytes: hard caps per API or remote call
    (None = no documented hard cap for a single transfer).
    prefer_chunk_seconds: recommended inference window (VAD/local chunking).
    """

    max_request_seconds: float | None = None
    max_request_bytes: int | None = None
    prefer_chunk_seconds: float | None = None
    notes: str = ""


@dataclass(frozen=True)
class DictLimits:
    """
    Per-model vocabulary / prompt budget (applied only when building
    the runtime dictionary payload — not when writing shared phrases).
    """

    max_phrases: int | None = None
    max_prompt_chars: int | None = None
    # Approximate token budget (chars ≈ tokens * 4) when models publish one
    max_prompt_tokens: int | None = None
    notes: str = ""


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
    # Modal class name (one container image per model); None = not Modal-deployable
    modal_cls: str | None = None
    audio_limits: AudioLimits = AudioLimits()
    dict_limits: DictLimits = DictLimits()


MODELS: dict[str, ModelSpec] = {
    "cohere-transcribe-2": ModelSpec(
        id="cohere-transcribe-2",
        display_name="Cohere Transcribe 2",
        languages=COHERE_LANGS,
        dict_format="none",
        dict_filename="cohere_transcribe_2.json",
        multilingual_lid=True,
        worker="cohere",
        implemented=False,
        modal_cls="CohereTranscribe2",
        audio_limits=AudioLimits(
            max_request_bytes=25 * 1024 * 1024,  # Cohere API: 25 MB / request
            prefer_chunk_seconds=None,
            notes="Official max upload 25MB; split longer files",
        ),
        dict_limits=DictLimits(notes="No custom vocabulary"),
    ),
    "qwen3-asr-1.7b": ModelSpec(
        id="qwen3-asr-1.7b",
        display_name="Qwen3-ASR 1.7B",
        languages=QWEN3_LANGS,
        dict_format="prompt_context",
        dict_filename="qwen3_asr.json",
        multilingual_lid=True,
        worker="qwen3",
        implemented=True,
        modal_cls="Qwen3Asr17b",
        audio_limits=AudioLimits(
            max_request_seconds=1200.0,  # native single-pass cap
            prefer_chunk_seconds=1200.0,
            notes="Native ≤1200s; longer audio must be chunked",
        ),
        dict_limits=DictLimits(
            max_prompt_tokens=10_000,  # official context enhancement cap
            notes="context / system prompt ≤10k tokens",
        ),
    ),
    "granite-speech-5.0-2b": ModelSpec(
        id="granite-speech-5.0-2b",
        display_name="IBM Granite Speech 5.0 2B",
        languages=GRANITE_LANGS,
        dict_format="keywords",
        dict_filename="granite_speech.json",
        multilingual_lid=False,
        worker="granite",
        implemented=False,
        modal_cls="GraniteSpeech502b",
        audio_limits=AudioLimits(
            max_request_seconds=120.0,  # ~2 min recommended / audio.cpp pass
            prefer_chunk_seconds=120.0,
            notes="Best ≤~2 min segments; split longer with VAD",
        ),
        dict_limits=DictLimits(
            max_phrases=2000,
            notes="keywords list capped at 2000",
        ),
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
        modal_cls="WhisperLargeV3",
        audio_limits=AudioLimits(
            max_request_seconds=None,  # file OK; inference is chunked
            max_request_bytes=200 * 1024 * 1024,  # Modal transfer guard
            prefer_chunk_seconds=30.0,
            notes="Inference via ≤30s VAD chunks; Modal transfer capped 200MB",
        ),
        dict_limits=DictLimits(
            max_prompt_chars=280,  # initial_prompt share of 448-token text ctx
            notes="initial_prompt ~280 chars; hotwords further capped in builder",
        ),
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
        modal_cls=None,  # cloud API, not a Modal GPU container
        audio_limits=AudioLimits(
            max_request_seconds=60.0,  # sync Recognize ~1 min
            prefer_chunk_seconds=50.0,
            notes="Sync API ~60s; we already chunk at ~50s",
        ),
        dict_limits=DictLimits(
            max_phrases=500,
            notes="speech_contexts phrase hints (practical sync budget)",
        ),
    ),
}


def modal_models() -> list[ModelSpec]:
    """Models that have a dedicated Modal container class."""
    return [m for m in MODELS.values() if m.modal_cls]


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


def fit_languages_to_model(
    spec: ModelSpec,
    languages: list[str] | None,
    autodetect: bool,
) -> tuple[list[str] | None, bool, list[str]]:
    """
    Drop languages the model cannot do; fall back to autodetect if needed.

    Returns (effective_languages, effective_autodetect, warning_lines).
    """
    warnings: list[str] = []
    if autodetect or not languages:
        return None, True, warnings

    missing = missing_languages(spec, languages)
    supported = [c for c in languages if c in spec.languages]

    if missing:
        warnings.append(
            f"{spec.id} does not support language(s): {','.join(missing)} — skipping them"
        )

    if supported:
        if missing:
            warnings.append(
                f"using supported languages only: {','.join(supported)}"
            )
        return supported, False, warnings

    # Nothing left from the user's list
    if spec.multilingual_lid:
        warnings.append(
            f"{spec.id} supports none of [{','.join(languages)}] — "
            "falling back to autodetect"
        )
        return None, True, warnings

    raise ValueError(
        f"{spec.id} supports none of [{','.join(languages)}] "
        "and has no language autodetect. Pick other languages or another model."
    )


def accepts_dictionary(spec: ModelSpec) -> bool:
    """True when the model can use a custom vocabulary / prompt bias."""
    return spec.dict_format != "none"


def dict_support_label(spec: ModelSpec) -> str:
    if spec.dict_format == "none":
        return "dict=no"
    return f"dict=yes ({spec.dict_format})"


def _first_eligible(
    *,
    languages: list[str] | None,
    autodetect: bool,
    include_google: bool,
    log: list[str],
    prefer_dictionary: bool = False,
) -> ModelSpec:
    """
    Walk priority. If prefer_dictionary, take the first eligible model that
    accepts a dictionary; otherwise first eligible overall.
    """
    fallback: ModelSpec | None = None
    for spec, reason in eligible_models(
        languages=languages,
        autodetect=autodetect,
        include_google=include_google,
    ):
        if reason:
            log.append(f"skipped {spec.id}: {reason}")
            continue
        if prefer_dictionary and not accepts_dictionary(spec):
            log.append(
                f"deferred {spec.id}: no dictionary support "
                "(dictionary was selected)"
            )
            if fallback is None:
                fallback = spec
            continue
        log.append(f"selected {spec.id}")
        return spec

    if prefer_dictionary and fallback is not None:
        log.append(
            f"selected {fallback.id} (no dict-capable eligible model; "
            "dictionary will be ignored)"
        )
        return fallback

    raise ValueError(
        "No eligible ASR model for the requested languages. "
        "Narrow ASR languages, use autodetect, or pick a model that covers them."
    )


def select_model(
    *,
    languages: list[str] | None,
    autodetect: bool,
    forced_id: str | None = None,
    include_google: bool = False,
    prefer_dictionary: bool = False,
) -> tuple[ModelSpec, list[str]]:
    """
    Pick first eligible model. Returns (spec, skip_log_lines).

    If a forced model cannot handle the *main* language (first in the list),
    automatically switch to the best eligible model for the full language set.
    Other unsupported langs are handled later by fit_languages_to_model.

    When prefer_dictionary is True (operator selected a dictionary), auto
    selection prefers models that accept custom vocabulary.
    """
    log: list[str] = []
    include_google = include_google or (forced_id == "google-stt")

    if forced_id and forced_id != "auto":
        spec = MODELS.get(forced_id)
        if spec is None:
            raise ValueError(f"Unknown ASR model: {forced_id}")
        original_id = spec.id

        if not spec.implemented:
            log.append(
                f"{spec.id} is a worker stub (not implemented yet) — "
                "switching to best eligible model"
            )
            replacement = _first_eligible(
                languages=languages,
                autodetect=autodetect,
                include_google=include_google,
                log=log,
                prefer_dictionary=prefer_dictionary,
            )
            log.append(f"auto-switched {original_id} → {replacement.id} (stub)")
            return replacement, log

        if prefer_dictionary and not accepts_dictionary(spec):
            log.append(
                f"{spec.id} ignores dictionaries ({dict_support_label(spec)}) — "
                "looking for a dict-capable model"
            )
            try:
                replacement = _first_eligible(
                    languages=languages,
                    autodetect=autodetect,
                    include_google=include_google,
                    log=log,
                    prefer_dictionary=True,
                )
            except ValueError:
                replacement = None
            if replacement is not None and accepts_dictionary(replacement):
                log.append(
                    f"auto-switched {original_id} → {replacement.id} (dictionary)"
                )
                spec = replacement
            else:
                log.append(
                    f"kept {original_id}: no dict-capable alternative; "
                    "dictionary will be ignored"
                )

        if not autodetect and languages and languages[0] not in spec.languages:
            main = languages[0]
            log.append(
                f"{spec.id} does not support main language {main!r} — "
                "switching to best eligible model"
            )
            replacement = _first_eligible(
                languages=languages,
                autodetect=False,
                include_google=include_google,
                log=log,
                prefer_dictionary=prefer_dictionary,
            )
            log.append(
                f"auto-switched → {replacement.id} (main language {main})"
            )
            return replacement, log

        if spec.id == original_id:
            log.append(f"selected {spec.id} (forced)")
        else:
            log.append(f"selected {spec.id}")
        return spec, log

    return (
        _first_eligible(
            languages=languages,
            autodetect=autodetect,
            include_google=include_google,
            log=log,
            prefer_dictionary=prefer_dictionary,
        ),
        log,
    )


def resolve_model(
    *,
    languages: list[str] | None = None,
    autodetect: bool = False,
    model_id: str | None = None,
    prefer_dictionary: bool = False,
) -> tuple[ModelSpec, list[str]]:
    forced = (model_id or os.environ.get("ASR_MODEL", "auto")).strip().lower()
    return select_model(
        languages=languages,
        autodetect=autodetect,
        forced_id=forced,
        prefer_dictionary=prefer_dictionary,
    )
