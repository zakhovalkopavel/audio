from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from app.dictionary import build_resulting_dictionary
from app.dictionary_formats import build_all_model_dictionaries


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build the shared phrases dictionary under dictionaries/ "
            "from a file in dictionary-sources/. "
            "Per-model formats are derived at ASR time."
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Source dictionary path (default: DICTIONARY_SOURCE_PATH)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Shared phrases output path (default: DICTIONARY_PATH)",
    )
    parser.add_argument(
        "--max-phrases",
        type=int,
        default=None,
        help=(
            "Optional cap on source-derived phrases "
            "(default: DICTIONARY_MAX_PHRASES; empty/0 = unlimited)"
        ),
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Also write cached per-model JSON files under DICTIONARIES_DIR",
    )
    return parser


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source = Path(
        args.source
        or os.environ.get(
            "DICTIONARY_SOURCE_PATH",
            "/dictionary-sources/japanese_terms_updated.json",
        )
    )
    output = Path(
        args.output
        or os.environ.get("DICTIONARY_PATH", "/dictionaries/budo_phrases.json")
    )
    from app.dictionary import parse_max_phrases

    max_phrases = (
        parse_max_phrases(args.max_phrases)
        if args.max_phrases is not None
        else parse_max_phrases(os.environ.get("DICTIONARY_MAX_PHRASES"))
    )

    if not source.is_file():
        print(f"Source dictionary not found: {source}", file=sys.stderr)
        return 1

    path = build_resulting_dictionary(source, output, max_phrases=max_phrases)
    cap = max_phrases if max_phrases is not None else "unlimited"
    print(f"Wrote {path} (shared phrases, max_phrases={cap})")

    if args.all_models:
        out_dir = Path(os.environ.get("DICTIONARIES_DIR", "/dictionaries"))
        written = build_all_model_dictionaries(
            source,
            output_dir=out_dir,
            max_phrases=max_phrases,
        )
        for w in written:
            print(f"Wrote {w}")
        print(f"Also wrote {len(written)} per-model cache files")

    return 0


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
