from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from app.asr.registry import (
    DEFAULT_ASR_LANGUAGES,
    DEFAULT_TRANSLATE_TO,
    language_catalog,
    parse_languages,
)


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
        # Prefer stats, then origin srt, then other text-like
        suf = p.suffix.lower()
        if suf in {".json", ".srt", ".txt", ".md", ".text"}:
            files.append(p)
    # Prefer *.stats.json then *.origin.srt
    def sort_key(path: Path) -> tuple:
        name = path.name.lower()
        if name.endswith(".stats.json"):
            return (0, name)
        if name.endswith(".origin.srt"):
            return (1, name)
        if path.suffix.lower() == ".srt":
            return (2, name)
        return (3, name)

    return sorted(files, key=sort_key)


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


def run_asr_interactive() -> AsrChoices:
    media = pick_media()
    langs, autodetect = pick_asr_languages()
    dictionary = maybe_build_phrases(pick_dictionary())
    return AsrChoices(
        media=media,
        asr_languages=langs,
        autodetect=autodetect,
        dictionary=dictionary,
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
