from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from app.dictionary import (
    build_hotwords,
    build_initial_prompt,
    load_phrases,
)
from app.extract import extract_audio
from app.srt import format_timestamp, write_srt
from app.translate import TARGET_LANGS, translate_segment_to_all


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract audio from a video, transcribe (Whisper or Google STT), "
            "translate each segment immediately, write EN/FR/RU SRT + stats."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to input video (typically under /media)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory for SRT/stats (default: SUBTITLES_DIR from env)",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=None,
        help="Directory for extracted WAV (default: AUDIO_DIR from env)",
    )
    parser.add_argument(
        "--asr-backend",
        choices=["whisper", "google"],
        default=None,
        help="ASR backend (default: ASR_BACKEND from env, else whisper)",
    )
    parser.add_argument(
        "--whisper-model",
        default=None,
        help="Whisper model size (default: WHISPER_MODEL from env)",
    )
    parser.add_argument(
        "--source-lang",
        default=None,
        choices=["en", "fr", "ru", "ja"],
        help="Force source language (Whisper: disables per-chunk detect)",
    )
    parser.add_argument(
        "--no-multilingual",
        action="store_true",
        help="Whisper only: disable per-chunk language detection",
    )
    parser.add_argument(
        "--dictionary",
        type=Path,
        default=None,
        help="Resulting dictionary path (default: DICTIONARY_PATH from env)",
    )
    parser.add_argument(
        "--no-dictionary",
        action="store_true",
        help="Do not use a vocabulary dictionary",
    )
    return parser


def _print_segment(seg) -> None:
    span = f"{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}"
    print(
        f"[{seg.index}] {span}  lang={seg.language} "
        f"lang_p={seg.language_probability:.3f}  "
        f"avg_logprob={seg.avg_logprob:.3f}  "
        f"no_speech={seg.no_speech_prob:.3f}  "
        f"comp={seg.compression_ratio:.3f}"
    )
    print(f"  src({seg.language}): {seg.text}")
    for lang in TARGET_LANGS:
        print(f"  {lang}: {seg.translations.get(lang, '')}")
    print(flush=True)


def _resolve_dictionary(args) -> tuple[Path | None, list[str], str | None, str | None]:
    if args.no_dictionary:
        return None, [], None, None

    raw = args.dictionary or os.environ.get(
        "DICTIONARY_PATH", "/dictionaries/budo_phrases.json"
    )
    candidate = Path(raw)
    if not candidate.is_file():
        if args.dictionary is not None:
            raise FileNotFoundError(f"Dictionary not found: {candidate}")
        return None, [], None, None

    phrases = load_phrases(candidate)
    return (
        candidate,
        phrases,
        build_initial_prompt(phrases) or None,
        build_hotwords(phrases) or None,
    )


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    video_path = args.input.resolve()
    if not video_path.is_file():
        print(f"Input not found: {video_path}", file=sys.stderr)
        return 1

    out_dir = Path(
        args.out_dir
        or os.environ.get("SUBTITLES_DIR", "/subtitles")
    ).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    audio_dir = Path(
        args.audio_dir
        or os.environ.get("AUDIO_DIR", "/audio")
    ).resolve()
    audio_dir.mkdir(parents=True, exist_ok=True)

    stem = video_path.stem

    backend = (
        args.asr_backend
        or os.environ.get("ASR_BACKEND", "whisper")
    ).strip().lower()
    whisper_model = args.whisper_model or os.environ.get("WHISPER_MODEL", "small")
    device = os.environ.get("DEVICE", "cpu")
    compute_type = os.environ.get("COMPUTE_TYPE", "int8")
    multilingual = not args.no_multilingual and args.source_lang is None

    try:
        dict_path, google_phrases, initial_prompt, hotwords = _resolve_dictionary(args)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if backend == "google":
        has_key = bool(os.environ.get("GOOGLE_API_KEY", "").strip())
        has_adc = bool(os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip())
        if not has_key and not has_adc:
            print(
                "Google ASR requires GOOGLE_API_KEY or GOOGLE_APPLICATION_CREDENTIALS "
                "in .env",
                file=sys.stderr,
            )
            return 1

    print(f"Video: {video_path}")
    print(f"ASR backend: {backend}")
    if backend == "whisper":
        print(f"Whisper model: {whisper_model} ({device}/{compute_type})")
        print(f"Multilingual chunks: {multilingual}")
    else:
        print(
            "Google Speech language: "
            f"{os.environ.get('GOOGLE_SPEECH_LANGUAGE', 'fr-FR')} "
            f"(model={os.environ.get('GOOGLE_SPEECH_MODEL', 'latest_long')})"
        )
    if dict_path:
        print(f"Dictionary: {dict_path} ({len(google_phrases)} phrases)")
    else:
        print("Dictionary: none")
    print(f"Audio dir: {audio_dir}")
    print(f"Subtitles dir: {out_dir}")
    print(flush=True)

    by_lang: dict[str, list[tuple[float, float, str]]] = {
        lang: [] for lang in TARGET_LANGS
    }
    stats: list[dict] = []

    wav_path = audio_dir / f"{stem}.wav"
    print("Extracting audio…", flush=True)
    extract_audio(video_path, wav_path)
    print(f"Wrote {wav_path}", flush=True)

    print("Transcribing + translating per segment…", flush=True)
    if backend == "google":
        from app.google_asr import iter_segments as iter_google

        segment_iter = iter_google(
            wav_path,
            source_lang=args.source_lang,
            phrases=google_phrases or None,
        )
    else:
        from app.transcribe import iter_segments as iter_whisper

        segment_iter = iter_whisper(
            wav_path,
            model_size=whisper_model,
            source_lang=args.source_lang,
            device=device,
            compute_type=compute_type,
            multilingual=multilingual,
            initial_prompt=initial_prompt,
            hotwords=hotwords,
        )

    for seg in segment_iter:
        seg.translations = translate_segment_to_all(seg.text, seg.language)
        _print_segment(seg)
        stats.append(seg.stats_dict())
        for lang in TARGET_LANGS:
            by_lang[lang].append(
                (seg.start, seg.end, seg.translations.get(lang, ""))
            )

    if not stats:
        print("No speech segments found.", file=sys.stderr)
        return 2

    for lang in TARGET_LANGS:
        srt_path = out_dir / f"{stem}.{lang}.srt"
        write_srt(srt_path, by_lang[lang])
        print(f"Wrote {srt_path}")

    stats_path = out_dir / f"{stem}.stats.json"
    summary = {
        "input": str(video_path),
        "audio": str(wav_path),
        "asr_backend": backend,
        "dictionary": str(dict_path) if dict_path else None,
        "segment_count": len(stats),
        "languages_seen": sorted({s["language"] for s in stats}),
        "segments": stats,
    }
    stats_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {stats_path}")
    print(f"Done. {len(stats)} segments.")
    return 0


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
