from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from app.asr.limits import format_limits
from app.asr.registry import (
    DEFAULT_ASR_LANGUAGES,
    DEFAULT_TRANSLATE_TO,
    MODELS,
    accepts_dictionary,
    dict_support_label,
    eligible_models,
    language_catalog,
    parse_languages,
    priority_ids,
)
from app.device import has_nvidia_gpu
from app.dictionary import load_phrases


MEDIA_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".webm",
    ".m4v",
    ".mpeg",
    ".mpg",
    ".wav",
    ".mp3",
    ".m4a",
    ".flac",
}

TRANSLATE_CHOICES = ("en", "fr", "ru", "uk")

# Model-named cache files — hide from default dict picker (shared phrases preferred)
_MODEL_DICT_NAMES = {
    "cohere_transcribe_2.json",
    "qwen3_asr.json",
    "granite_speech.json",
    "whisper.json",
    "google_stt.json",
}


@dataclass
class AsrChoices:
    media: Path
    asr_languages: list[str] | None
    autodetect: bool
    dictionary: Path | None
    asr_model: str  # "auto" or model id
    asr_runtime: str  # auto|local|modal


@dataclass
class TranslateChoices:
    input_path: Path
    translate_to: list[str]
    dictionary: Path | None
    source_lang_override: str | None


def media_dir() -> Path:
    return Path(os.environ.get("MEDIA_DIR", "/media"))


def subtitles_dir() -> Path:
    return Path(os.environ.get("SUBTITLES_DIR", "/subtitles"))


def dictionary_sources_dir() -> Path:
    return Path(os.environ.get("DICTIONARY_SOURCES_DIR", "/dictionary-sources"))


def dictionaries_dir() -> Path:
    return Path(os.environ.get("DICTIONARIES_DIR", "/dictionaries"))


def list_media_files(root: Path | None = None) -> list[Path]:
    base = root or media_dir()
    if not base.is_dir():
        return []
    return [
        p
        for p in sorted(base.iterdir())
        if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS
    ]


def list_dictionary_candidates() -> list[Path]:
    paths: list[Path] = []
    for folder in (dictionaries_dir(), dictionary_sources_dir()):
        if not folder.is_dir():
            continue
        for p in sorted(folder.iterdir()):
            if not p.is_file() or p.suffix.lower() not in {".json", ".txt"}:
                continue
            if p.name.startswith("."):
                continue
            if p.name in _MODEL_DICT_NAMES:
                continue
            paths.append(p)
    return paths


def list_translate_inputs() -> list[Path]:
    base = subtitles_dir()
    if not base.is_dir():
        return []
    files = []
    for p in sorted(base.iterdir()):
        if not p.is_file() or p.name.startswith("."):
            continue
        suf = p.suffix.lower()
        if suf in {".json", ".srt", ".txt", ".md", ".text"}:
            files.append(p)

    # Versioned stats first (newest name last lexically ≈ latest stamp),
    # then unversioned latest aliases, then other SRT/text.
    def sort_key(path: Path) -> tuple:
        name = path.name.lower()
        parts = name.split(".")
        # media.model.YYYYMMDD-HHMMSS.stats.json → versioned
        versioned_stats = name.endswith(".stats.json") and len(parts) >= 5
        versioned_origin = name.endswith(".origin.srt") and len(parts) >= 5
        if versioned_stats:
            return (0, name)
        if name.endswith(".stats.json"):
            return (1, name)  # unversioned latest
        if versioned_origin:
            return (2, name)
        if name.endswith(".origin.srt"):
            return (3, name)
        if path.suffix.lower() == ".srt":
            return (4, name)
        return (5, name)

    return sorted(files, key=sort_key, reverse=False)


def _prompt_index(prompt: str, lo: int, hi: int) -> int:
    while True:
        raw = input(prompt).strip()
        if not raw.isdigit():
            print(f"Enter a number {lo}-{hi}")
            continue
        value = int(raw)
        if lo <= value <= hi:
            return value
        print(f"Enter a number {lo}-{hi}")


def _parse_multi(
    raw: str,
    *,
    allowed: list[str],
    defaults: list[str],
) -> list[str]:
    text = raw.strip().lower()
    if not text:
        return list(defaults)
    if text in {"all", "*"}:
        return list(allowed)
    parts = []
    for token in text.replace(" ", ",").split(","):
        code = token.strip()
        if not code:
            continue
        if code.isdigit():
            idx = int(code) - 1
            if 0 <= idx < len(allowed):
                parts.append(allowed[idx])
            continue
        if code in allowed:
            parts.append(code)
    out: list[str] = []
    seen: set[str] = set()
    for c in parts:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out or list(defaults)


def pick_media() -> Path:
    files = list_media_files()
    if not files:
        raise FileNotFoundError(
            f"No media files found in {media_dir()}/ — drop a video there first."
        )
    print(f"Media in {media_dir()}/:")
    for i, path in enumerate(files, start=1):
        print(f"  {i:2d}) {path.name}")
    print()
    choice = _prompt_index(f"Choose a file [1-{len(files)}]: ", 1, len(files))
    return files[choice - 1]


def pick_asr_languages() -> tuple[list[str] | None, bool]:
    catalog = language_catalog()
    suggested = parse_languages(os.environ.get("ASR_LANGUAGES")) or list(
        DEFAULT_ASR_LANGUAGES
    )
    suggested = [c for c in suggested if c in catalog] or list(DEFAULT_ASR_LANGUAGES)

    print("\nASR languages (spoken in the audio):")
    print("  0) autodetect")
    for i, code in enumerate(catalog, start=1):
        mark = "*" if code in suggested else " "
        print(f"  {i:2d}{mark}) {code}")
    print(
        f"\nEnter numbers or codes (comma-separated), empty = suggested "
        f"[{','.join(suggested)}], or 0 = autodetect:"
    )
    raw = input("> ").strip().lower()
    if raw in {"0", "auto", "autodetect"}:
        return None, True
    if not raw:
        return suggested, False
    selected = _parse_multi(raw, allowed=catalog, defaults=suggested)
    selected = [c for c in selected if c != "0" and c in catalog]
    if not selected:
        return suggested, False
    return selected, False


def pick_translate_to() -> list[str]:
    allowed = list(TRANSLATE_CHOICES)
    suggested = parse_languages(os.environ.get("TRANSLATE_TO")) or list(
        DEFAULT_TRANSLATE_TO
    )
    suggested = [c for c in suggested if c in allowed] or list(DEFAULT_TRANSLATE_TO)

    print("\nTranslation targets:")
    for i, code in enumerate(allowed, start=1):
        mark = "*" if code in suggested else " "
        print(f"  {i:2d}{mark}) {code}")
    print(
        f"\nEnter numbers or codes (comma-separated), empty = "
        f"[{','.join(suggested)}]:"
    )
    raw = input("> ").strip()
    selected = _parse_multi(raw, allowed=allowed, defaults=suggested)
    return [c for c in selected if c in allowed]


def pick_dictionary() -> Path | None:
    candidates = list_dictionary_candidates()
    print("\nDictionary (shared phrases / source):")
    print("  0) none")
    if not candidates:
        print("  (no files in dictionaries/ or dictionary-sources/)")
        _ = input("Choose [0]: ").strip() or "0"
        return None

    for i, path in enumerate(candidates, start=1):
        print(f"  {i:2d}) {path}")
    print()
    choice = _prompt_index(
        f"Choose a dictionary [0-{len(candidates)}]: ", 0, len(candidates)
    )
    if choice == 0:
        return None
    return candidates[choice - 1]


def maybe_build_phrases(path: Path | None) -> Path | None:
    """If a source dump is chosen, offer to build the shared phrases file."""
    if path is None or not path.is_file():
        return path
    sources_root = dictionary_sources_dir().resolve()
    try:
        path.resolve().relative_to(sources_root)
        is_source = True
    except ValueError:
        is_source = "dictionary-sources" in path.parts

    if not is_source:
        return path

    default_out = Path(
        os.environ.get("DICTIONARY_PATH", str(dictionaries_dir() / "budo_phrases.json"))
    )
    print(
        f"\nSelected source dump: {path.name}\n"
        f"Build shared phrases → {default_out}? [Y/n]: ",
        end="",
    )
    answer = input().strip().lower()
    if answer in {"", "y", "yes"}:
        from app.dictionary import build_resulting_dictionary

        try:
            max_phrases = int(os.environ.get("DICTIONARY_MAX_PHRASES", "200"))
        except ValueError:
            max_phrases = 200
        written = build_resulting_dictionary(
            path, default_out, max_phrases=max_phrases
        )
        print(f"  Wrote {written}")
        return written
    return path


def pick_translate_input() -> Path:
    files = list_translate_inputs()
    print(f"\nTranslate input (from {subtitles_dir()}/ or type a path):")
    print("  0) enter a custom path")
    for i, path in enumerate(files, start=1):
        print(f"  {i:2d}) {path.name}")
    print()
    if not files:
        raw = input("Path: ").strip()
        if not raw:
            raise FileNotFoundError("No translate input selected.")
        path = Path(raw)
        if not path.is_file():
            raise FileNotFoundError(f"Not found: {path}")
        return path

    choice = _prompt_index(
        f"Choose [0-{len(files)}]: ", 0, len(files)
    )
    if choice == 0:
        raw = input("Path: ").strip()
        path = Path(raw)
        if not path.is_file():
            raise FileNotFoundError(f"Not found: {path}")
        return path
    return files[choice - 1]


def dictionary_size_summary(path: Path | None) -> str:
    if path is None or not path.is_file():
        return "none"
    try:
        n = len(load_phrases(path))
    except Exception as exc:  # noqa: BLE001
        return f"{path.name} (unreadable: {exc})"
    # rough size on disk
    try:
        kb = path.stat().st_size / 1024.0
        size = f"{kb:.1f} KiB"
    except OSError:
        size = "?"
    return f"{path.name}: {n} phrases, {size}"


def pick_asr_model(
    *,
    languages: list[str] | None,
    autodetect: bool,
    dictionary: Path | None = None,
) -> str:
    """Pick auto or a concrete model id. Dictionary selection reorders the list."""
    want_dict = dictionary is not None
    phrase_n = 0
    if want_dict:
        try:
            phrase_n = len(load_phrases(dictionary))
        except Exception:  # noqa: BLE001
            phrase_n = 0

    seen: set[str] = set()
    rows: list[tuple[str, str, str, bool]] = []  # id, display, note, accepts_dict
    for spec, reason in eligible_models(
        languages=languages,
        autodetect=autodetect,
        include_google=True,
    ):
        seen.add(spec.id)
        if reason.startswith("missing "):
            note = f"{reason} (will skip those langs or autodetect)"
        else:
            note = reason or "eligible"
        rows.append((spec.id, spec.display_name, note, accepts_dictionary(spec)))
    for mid in list(priority_ids()) + list(MODELS.keys()):
        if mid in seen:
            continue
        spec = MODELS.get(mid)
        if spec is None:
            continue
        seen.add(mid)
        rows.append(
            (spec.id, spec.display_name, "not in priority path", accepts_dictionary(spec))
        )

    # Ready models first, then stubs; with a dictionary, dict-capable ready first
    def _row_rank(row: tuple[str, str, str, bool]) -> tuple[int, int]:
        mid, _name, _note, ok_dict = row
        ready = 0 if MODELS[mid].implemented else 1
        dict_rank = 0 if (not want_dict or ok_dict) else 1
        return (ready, dict_rank)

    rows.sort(key=_row_rank)

    print("\nASR model:")
    if want_dict:
        print(
            f"  dictionary selected → {dictionary_size_summary(dictionary)}\n"
            "  tip: ready dict-capable models first; auto skips stubs. "
            "Cohere = dict=no."
        )
        print("  0) auto (first eligible that accepts dictionary)")
    else:
        print("  0) auto (first eligible by ASR_PRIORITY; stubs skipped)")
    for i, (mid, name, note, _ok) in enumerate(rows, start=1):
        spec = MODELS[mid]
        flags = [
            "ready" if spec.implemented else "stub",
            "modal" if spec.modal_cls else "no-modal",
            dict_support_label(spec),
        ]
        if want_dict and not accepts_dictionary(spec):
            flags.append("will-ignore-dict")
        print(f"  {i:2d}) {name} [{mid}] ({', '.join(flags)}; {note})")
        print(f"       limits: {format_limits(spec.audio_limits)}")
    if want_dict and phrase_n:
        print(f"\n  (dictionary has {phrase_n} phrases)")
    print("\nEnter number or model id, empty = auto:")
    raw = input("> ").strip().lower()
    if not raw or raw in {"0", "auto"}:
        return "auto"
    if raw.isdigit():
        idx = int(raw)
        if idx == 0:
            return "auto"
        if 1 <= idx <= len(rows):
            chosen = rows[idx - 1][0]
            if not MODELS[chosen].implemented:
                print(
                    f"{chosen} is a stub; using auto (next ready model) instead"
                )
                return "auto"
            return chosen
        print("Invalid number; using auto")
        return "auto"
    if raw in MODELS:
        if not MODELS[raw].implemented:
            print(f"{raw} is a stub; using auto (next ready model) instead")
            return "auto"
        return raw
    print(f"Unknown model {raw!r}; using auto")
    return "auto"


def pick_asr_runtime() -> str:
    gpu = has_nvidia_gpu()
    suggested = "local" if gpu else "modal"
    print("\nASR runtime:")
    print(
        "  tip: “local GPU” = this machine only. "
        "Modal always runs on a cloud GPU (ASR_MODAL_GPU)."
    )
    if gpu:
        print(f"  0) auto → local   [this host has an NVIDIA GPU]")
    else:
        print(
            f"  0) auto → modal  [this host has no NVIDIA GPU → use cloud GPU]"
        )
    print("  1) local          run on this host (CPU if no local GPU)")
    print(
        "  2) modal          run on Modal cloud GPU "
        "(make asr-deploy + MODAL_TOKEN_*)"
    )
    print(f"\nEnter 0-2 or auto|local|modal, empty = auto (→ {suggested}):")
    raw = input("> ").strip().lower()
    if not raw or raw in {"0", "auto"}:
        return "auto"
    if raw in {"1", "local"}:
        return "local"
    if raw in {"2", "modal"}:
        return "modal"
    print("Invalid runtime; using auto")
    return "auto"


def run_asr_interactive() -> AsrChoices:
    # Sequence: media → languages → dictionary → model → runtime
    # Dictionary comes before model so dict support can change ranking / auto.
    media = pick_media()
    langs, autodetect = pick_asr_languages()
    dictionary = maybe_build_phrases(pick_dictionary())
    if dictionary is not None:
        print(f"\nUsing dictionary: {dictionary_size_summary(dictionary)}")
    asr_model = pick_asr_model(
        languages=langs,
        autodetect=autodetect,
        dictionary=dictionary,
    )
    asr_runtime = pick_asr_runtime()
    return AsrChoices(
        media=media,
        asr_languages=langs,
        autodetect=autodetect,
        dictionary=dictionary,
        asr_model=asr_model,
        asr_runtime=asr_runtime,
    )


def run_translate_interactive() -> TranslateChoices:
    input_path = pick_translate_input()
    translate_to = pick_translate_to()
    dictionary = pick_dictionary()
    return TranslateChoices(
        input_path=input_path,
        translate_to=translate_to,
        dictionary=dictionary,
        source_lang_override=None,
    )
