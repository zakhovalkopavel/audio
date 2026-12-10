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


def _flush_asr_partial(
    *,
    paths,
    ckpt,
    origin_cues: list,
    stats: list[dict],
    video_path: Path,
    wav_path: Path,
    fp: str,
    spec_id: str,
    runtime: str,
    asr_languages,
    autodetect: bool,
    dict_path: Path | None,
    skip_log: list[str],
    chunk_end: float,
    final: bool = False,
) -> None:
    """Rewrite origin/stats (+ latest) and checkpoint after each chunk."""
    from app.asr.checkpoint import mark_complete, save_checkpoint

    write_srt(paths.origin, origin_cues)
    write_srt(paths.latest_origin, origin_cues)
    summary = {
        "input": str(video_path),
        "audio": str(wav_path),
        "version_stem": paths.version_stem,
        "run_stamp": paths.stamp,
        "fingerprint": fp,
        "origin_srt": str(paths.origin),
        "asr_model": spec_id,
        "asr_runtime": runtime,
        "asr_languages": asr_languages,
        "autodetect": autodetect,
        "dictionary": str(dict_path) if dict_path else None,
        "skip_log": skip_log,
        "partial": not final,
        "segment_count": len(stats),
        "languages_seen": sorted({s["language"] for s in stats}),
        "segments": stats,
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    paths.stats.write_text(text, encoding="utf-8")
    paths.latest_stats.write_text(text, encoding="utf-8")

    ckpt.segments = stats
    ckpt.resume_after_sec = float(chunk_end)
    if final:
        mark_complete(ckpt)
    else:
        save_checkpoint(ckpt)
    print(
        f"  ↳ appended chunk → {paths.origin.name} "
        f"({len(stats)} segments, through {chunk_end:.1f}s)",
        flush=True,
    )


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
    from app.asr.checkpoint import (
        checkpoint_path,
        load_checkpoint,
        make_fingerprint,
        new_checkpoint,
        save_checkpoint,
    )
    from app.asr.outputs import AsrOutputPaths, asr_output_paths
    from app.asr.registry import resolve_model
    from app.device import resolve_runtime as _resolve_runtime

    # Resolve model early so checkpoint key uses the concrete id
    try:
        spec_peek, _peek_log = resolve_model(
            languages=asr_languages,
            autodetect=autodetect,
            model_id=model_id,
            prefer_dictionary=dict_path is not None,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ASR setup failed: {exc}", file=sys.stderr)
        return 1

    runtime_resolved = _resolve_runtime(runtime_pref)
    fp = make_fingerprint(
        media_stem=stem,
        model_id=spec_peek.id,
        runtime=runtime_resolved,
        languages=asr_languages,
        autodetect=autodetect,
        dictionary=dict_path,
        audio_path=wav_path,
    )
    ckpt_file = checkpoint_path(out_dir, stem, spec_peek.id)
    existing = load_checkpoint(ckpt_file)

    if (
        existing is not None
        and existing.fingerprint == fp
        and existing.is_complete
    ):
        print(
            f"ASR already finished for this media/model/options "
            f"(version {existing.version_stem}, "
            f"{len(existing.segments)} segments). "
            f"Checkpoint: {ckpt_file.name}",
            flush=True,
        )
        return 0

    resume_after = 0.0
    start_index = 0
    stats: list[dict] = []
    origin_cues: list[tuple[float, float, str]] = []
    ckpt = None

    if (
        existing is not None
        and existing.fingerprint == fp
        and existing.is_resumable
    ):
        ckpt = existing
        stats = list(existing.segments)
        origin_cues = [
            (float(s["start"]), float(s["end"]), str(s["text"])) for s in stats
        ]
        resume_after = float(existing.resume_after_sec)
        start_index = len(stats)
        print(
            f"Resuming interrupted ASR after {resume_after:.1f}s "
            f"({len(stats)} segments kept; version {ckpt.version_stem})",
            flush=True,
        )
    elif existing is not None and existing.fingerprint != fp:
        print(
            f"Ignoring prior checkpoint {ckpt_file.name} "
            "(options or audio changed)",
            flush=True,
        )

    # Paths + checkpoint before the iterator so each chunk can append outputs
    if ckpt is None:
        paths = asr_output_paths(out_dir, stem, spec_peek.id)
        ckpt = new_checkpoint(
            ckpt_file,
            fingerprint=fp,
            version_stem=paths.version_stem,
            stamp=paths.stamp,
            meta={
                "input": str(video_path),
                "audio": str(wav_path),
                "asr_model": spec_peek.id,
                "asr_runtime": runtime_resolved,
                "asr_languages": asr_languages,
                "autodetect": autodetect,
                "dictionary": str(dict_path) if dict_path else None,
            },
        )
        save_checkpoint(ckpt)
    else:
        paths = AsrOutputPaths(
            version_stem=ckpt.version_stem,
            stamp=ckpt.stamp,
            model_id=spec_peek.id,
            origin=out_dir / f"{ckpt.version_stem}.origin.srt",
            stats=out_dir / f"{ckpt.version_stem}.stats.json",
            latest_origin=out_dir / f"{stem}.origin.srt",
            latest_stats=out_dir / f"{stem}.stats.json",
        )
        if origin_cues:
            write_srt(paths.origin, origin_cues)
            write_srt(paths.latest_origin, origin_cues)

    skip_log_box: list[str] = []
    runtime_box = {"value": runtime_resolved}

    def _on_chunk_done(chunk_end: float) -> None:
        _flush_asr_partial(
            paths=paths,
            ckpt=ckpt,
            origin_cues=origin_cues,
            stats=stats,
            video_path=video_path,
            wav_path=wav_path,
            fp=fp,
            spec_id=spec_peek.id,
            runtime=runtime_box["value"],
            asr_languages=asr_languages,
            autodetect=autodetect,
            dict_path=dict_path,
            skip_log=skip_log_box,
            chunk_end=chunk_end,
            final=False,
        )

    try:
        spec, runtime, skip_log, segment_iter = iter_asr_segments(
            wav_path,
            languages=asr_languages,
            autodetect=autodetect,
            dictionary_path=dict_path,
            model_id=model_id,
            runtime=runtime_pref,
            resume_after_sec=resume_after,
            start_index=start_index,
            on_chunk_done=_on_chunk_done,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ASR setup failed: {exc}", file=sys.stderr)
        return 1

    skip_log_box[:] = skip_log
    runtime_box["value"] = runtime

    for line in skip_log:
        print(f"  {line}")
    print(f"ASR model: {spec.display_name} ({spec.id})")
    print(
        f"ASR runtime: {runtime} "
        f"(requested={runtime_pref}; "
        f"{'Modal cloud GPU' if runtime == 'modal' else 'this host'})"
    )
    print("Transcribing…", flush=True)

    try:
        for seg in segment_iter:
            _print_asr_segment(seg)
            stats.append(seg.stats_dict())
            origin_cues.append((seg.start, seg.end, seg.text))
    except KeyboardInterrupt:
        end = float(stats[-1]["end"]) if stats else resume_after
        if stats:
            _flush_asr_partial(
                paths=paths,
                ckpt=ckpt,
                origin_cues=origin_cues,
                stats=stats,
                video_path=video_path,
                wav_path=wav_path,
                fp=fp,
                spec_id=spec.id,
                runtime=runtime,
                asr_languages=asr_languages,
                autodetect=autodetect,
                dict_path=dict_path,
                skip_log=skip_log,
                chunk_end=end,
                final=False,
            )
        print(
            f"\nInterrupted — progress saved "
            f"({len(stats)} segments through {end:.1f}s). "
            f"Re-run with the same options to continue.",
            file=sys.stderr,
        )
        return 130
    except NotImplementedError as exc:
        print(f"ASR worker not implemented: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"ASR failed: {exc}", file=sys.stderr)
        if stats:
            end = float(stats[-1]["end"])
            _flush_asr_partial(
                paths=paths,
                ckpt=ckpt,
                origin_cues=origin_cues,
                stats=stats,
                video_path=video_path,
                wav_path=wav_path,
                fp=fp,
                spec_id=spec.id,
                runtime=runtime,
                asr_languages=asr_languages,
                autodetect=autodetect,
                dict_path=dict_path,
                skip_log=skip_log,
                chunk_end=end,
                final=False,
            )
            print(
                f"Partial progress kept in {paths.origin.name} "
                f"({len(stats)} segments).",
                file=sys.stderr,
            )
        return 1

    if not stats:
        print("No speech segments found.", file=sys.stderr)
        return 2

    end = float(stats[-1]["end"])
    _flush_asr_partial(
        paths=paths,
        ckpt=ckpt,
        origin_cues=origin_cues,
        stats=stats,
        video_path=video_path,
        wav_path=wav_path,
        fp=fp,
        spec_id=spec.id,
        runtime=runtime,
        asr_languages=asr_languages,
        autodetect=autodetect,
        dict_path=dict_path,
        skip_log=skip_log,
        chunk_end=end,
        final=True,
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
