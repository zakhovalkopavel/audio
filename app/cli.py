from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from app.asr.registry import DEFAULT_ASR_LANGUAGES, parse_languages
from app.device import device_summary, resolve_runtime
from app.extract import extract_audio
from app.srt import format_timestamp, write_srt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audio ASR and translation (separate commands)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    asr = sub.add_parser("asr", help="Transcribe media → origin.srt + stats.json")
    asr.add_argument("input", type=Path, nargs="?", default=None)
    asr.add_argument("--interactive", action="store_true")
    asr.add_argument("--out-dir", type=Path, default=None)
    asr.add_argument("--audio-dir", type=Path, default=None)
    asr.add_argument("--languages", default=None)
    asr.add_argument("--autodetect", action="store_true")
    asr.add_argument("--dictionary", type=Path, default=None)
    asr.add_argument("--no-dictionary", action="store_true")
    asr.add_argument("--asr-model", default=None)
    asr.add_argument(
        "--asr-runtime", choices=["auto", "local", "modal"], default=None
    )
    asr.add_argument("--whisper-model", default=None)

    tr = sub.add_parser(
        "translate",
        help="Translate stats/SRT/any text → language outputs",
    )
    tr.add_argument("input", type=Path, nargs="?", default=None)
    tr.add_argument("--interactive", action="store_true")
    tr.add_argument("--out-dir", type=Path, default=None)
    tr.add_argument("--translate-to", default=None)
    tr.add_argument(
        "--source-lang",
        default=None,
        help="Force one source language for all units (default: per-unit detect)",
    )
    tr.add_argument(
        "--dictionary",
        type=Path,
        default=None,
        help="Phrases file — protect terms during MT",
    )
    tr.add_argument("--no-dictionary", action="store_true")

    return parser


def _print_asr_segment(seg) -> None:
    span = f"{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}"
    print(
        f"[{seg.index}] {span}  lang={seg.language} "
        f"lang_p={seg.language_probability:.3f}  "
        f"avg_logprob={seg.avg_logprob:.3f}"
    )
    print(f"  {seg.text}")
    print(flush=True)


def run_asr(args: argparse.Namespace) -> int:
    use_interactive = args.interactive or args.input is None
    if use_interactive:
        from app.interactive import run_asr_interactive

        try:
            choices = run_asr_interactive()
        except (EOFError, KeyboardInterrupt):
            print("\nCancelled.", file=sys.stderr)
            return 130
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        video_path = choices.media.resolve()
        asr_languages = choices.asr_languages
        autodetect = choices.autodetect
        dict_path = None if args.no_dictionary else choices.dictionary
        model_id = choices.asr_model
        runtime_pref = choices.asr_runtime
    else:
        video_path = args.input.resolve()
        if args.autodetect:
            asr_languages = None
            autodetect = True
        elif args.languages:
            asr_languages = parse_languages(args.languages)
            autodetect = False
        else:
            asr_languages = parse_languages(
                os.environ.get("ASR_LANGUAGES")
            ) or list(DEFAULT_ASR_LANGUAGES)
            autodetect = False

        if args.no_dictionary:
            dict_path = None
        elif args.dictionary:
            dict_path = args.dictionary
        else:
            env_dict = os.environ.get("DICTIONARY_PATH", "").strip()
            dict_path = Path(env_dict) if env_dict else None
            if dict_path and not dict_path.is_file():
                dict_path = None

        model_id = args.asr_model or os.environ.get("ASR_MODEL", "auto")
        runtime_pref = args.asr_runtime or os.environ.get("ASR_RUNTIME", "auto")

    if not video_path.is_file():
        print(f"Input not found: {video_path}", file=sys.stderr)
        return 1

    if args.whisper_model:
        os.environ["WHISPER_MODEL"] = args.whisper_model

    if dict_path is not None:
        dict_path = Path(dict_path)
        if not dict_path.is_file():
            print(f"Dictionary not found: {dict_path}", file=sys.stderr)
            return 1

    out_dir = Path(
        args.out_dir or os.environ.get("SUBTITLES_DIR", "/subtitles")
    ).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = Path(
        args.audio_dir or os.environ.get("AUDIO_DIR", "/audio")
    ).resolve()
    audio_dir.mkdir(parents=True, exist_ok=True)

    stem = video_path.stem

    print(f"Video: {video_path}")
    print(f"Device: {device_summary(runtime=runtime_pref)}")
    if autodetect:
        print("ASR languages: autodetect")
    else:
        print(f"ASR languages: {','.join(asr_languages or [])}")
    print(f"ASR model request: {model_id}")
    print(
        f"ASR runtime request: {runtime_pref} "
        f"(resolved={resolve_runtime(runtime_pref)}; "
        f"Modal = cloud GPU, not host GPU)"
    )
    print(f"Dictionary: {dict_path or 'none'}")
    print(f"Audio dir: {audio_dir}")
    print(f"Subtitles dir: {out_dir}")
    print(flush=True)

    wav_path = audio_dir / f"{stem}.wav"
    print("Extracting audio…", flush=True)
    extract_audio(video_path, wav_path)
    print(f"Wrote {wav_path}", flush=True)

    from app.asr.backend import iter_asr_segments

    try:
        spec, runtime, skip_log, segment_iter = iter_asr_segments(
            wav_path,
            languages=asr_languages,
            autodetect=autodetect,
            dictionary_path=dict_path,
            model_id=model_id,
            runtime=runtime_pref,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ASR setup failed: {exc}", file=sys.stderr)
        return 1

    for line in skip_log:
        print(f"  {line}")
    print(f"ASR model: {spec.display_name} ({spec.id})")
    print(
        f"ASR runtime: {runtime} "
        f"(requested={runtime_pref}; "
        f"{'Modal cloud GPU' if runtime == 'modal' else 'this host'})"
    )
    print("Transcribing…", flush=True)

    origin_cues: list[tuple[float, float, str]] = []
    stats: list[dict] = []

    try:
        for seg in segment_iter:
            _print_asr_segment(seg)
            stats.append(seg.stats_dict())
            origin_cues.append((seg.start, seg.end, seg.text))
    except NotImplementedError as exc:
        print(f"ASR worker not implemented: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"ASR failed: {exc}", file=sys.stderr)
        return 1

    if not stats:
        print("No speech segments found.", file=sys.stderr)
        return 2

    from app.asr.outputs import asr_output_paths

    paths = asr_output_paths(out_dir, stem, spec.id)
    write_srt(paths.origin, origin_cues)
    print(f"Wrote {paths.origin}")

    summary = {
        "input": str(video_path),
        "audio": str(wav_path),
        "version_stem": paths.version_stem,
        "run_stamp": paths.stamp,
        "origin_srt": str(paths.origin),
        "asr_model": spec.id,
        "asr_runtime": runtime,
        "asr_languages": asr_languages,
        "autodetect": autodetect,
        "dictionary": str(dict_path) if dict_path else None,
        "skip_log": skip_log,
        "segment_count": len(stats),
        "languages_seen": sorted({s["language"] for s in stats}),
        "segments": stats,
    }
    paths.stats.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {paths.stats}")

    # Unversioned “latest” aliases for this media (overwrite OK)
    write_srt(paths.latest_origin, origin_cues)
    paths.latest_stats.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Updated latest → {paths.latest_origin.name}, {paths.latest_stats.name}")
    print(
        f"Done ASR. {len(stats)} segments "
        f"(version {paths.version_stem}). Next: make translate"
    )
    return 0


def run_translate(args: argparse.Namespace) -> int:
    from app.term_protect import load_protect_phrases
    from app.translate import resolve_translate_to, translate_segment_to_targets
    from app.translate_input import load_units, output_stem

    use_interactive = args.interactive or args.input is None
    source_override = args.source_lang

    if use_interactive:
        from app.interactive import run_translate_interactive

        try:
            choices = run_translate_interactive()
        except (EOFError, KeyboardInterrupt):
            print("\nCancelled.", file=sys.stderr)
            return 130
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        input_path = choices.input_path.resolve()
        translate_to = choices.translate_to
        dict_path = None if args.no_dictionary else choices.dictionary
        if choices.source_lang_override:
            source_override = choices.source_lang_override
    else:
        input_path = args.input.resolve()
        translate_to = resolve_translate_to(args.translate_to)
        if args.no_dictionary:
            dict_path = None
        elif args.dictionary:
            dict_path = args.dictionary
        else:
            env_dict = os.environ.get("DICTIONARY_PATH", "").strip()
            dict_path = Path(env_dict) if env_dict else None
            if dict_path and not dict_path.is_file():
                dict_path = None

    if not input_path.is_file():
        print(f"Input not found: {input_path}", file=sys.stderr)
        return 1

    if dict_path is not None:
        dict_path = Path(dict_path)
        if not dict_path.is_file():
            print(f"Dictionary not found: {dict_path}", file=sys.stderr)
            return 1

    kind, units = load_units(input_path, source_lang_override=source_override)
    if not units:
        print("No text units found.", file=sys.stderr)
        return 2

    langs_seen = sorted({u.language for u in units})
    print(f"Input: {input_path} ({kind}, {len(units)} units)")
    print(f"Detected source langs: {','.join(langs_seen)}")
    if source_override:
        print(f"Source override: {source_override}")
    print(f"Translate to: {','.join(translate_to)}")
    print(f"Dictionary (term protect): {dict_path or 'none'}")
    print(flush=True)

    # Output dir: beside input if under subtitles, else SUBTITLES_DIR / --out-dir
    subtitles_root = Path(os.environ.get("SUBTITLES_DIR", "/subtitles")).resolve()
    if args.out_dir:
        out_dir = Path(args.out_dir).resolve()
    else:
        try:
            input_path.resolve().relative_to(subtitles_root)
            out_dir = input_path.parent.resolve()
        except ValueError:
            out_dir = subtitles_root
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = output_stem(input_path)

    phrases = load_protect_phrases(dict_path)

    by_lang: dict[str, list] = {lang: [] for lang in translate_to}

    for unit in units:
        print(
            f"[{unit.index}] lang={unit.language}: {unit.text[:80]}"
            f"{'…' if len(unit.text) > 80 else ''}",
            flush=True,
        )
        translations = translate_segment_to_targets(
            unit.text,
            unit.language,
            translate_to,
            protect_phrases=phrases,
        )
        for lang in translate_to:
            text = translations.get(lang, "")
            print(f"  → {lang}: {text[:80]}{'…' if len(text) > 80 else ''}")
            if kind in {"stats", "srt"} and unit.start is not None and unit.end is not None:
                by_lang[lang].append((unit.start, unit.end, text))
            else:
                by_lang[lang].append(text)
        print(flush=True)

    for lang in translate_to:
        if kind in {"stats", "srt"}:
            path = out_dir / f"{stem}.{lang}.srt"
            write_srt(path, by_lang[lang])
        else:
            path = out_dir / f"{stem}.{lang}.txt"
            path.write_text(
                "\n\n".join(by_lang[lang]) + "\n",
                encoding="utf-8",
            )
        print(f"Wrote {path}")

    print(f"Done translate. {len(units)} units → {','.join(translate_to)}")
    return 0


def run(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "asr":
        return run_asr(args)
    if args.command == "translate":
        return run_translate(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
