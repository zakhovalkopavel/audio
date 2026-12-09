from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from app.dictionary import build_resulting_dictionary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build a model-ready dictionary under dictionaries/ "
            "from a file in dictionary-sources/."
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
        help="Resulting dictionary path (default: DICTIONARY_PATH)",
    )
    parser.add_argument(
        "--max-phrases",
        type=int,
        default=None,
        help="Max phrases to keep (default: DICTIONARY_MAX_PHRASES or 200)",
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
    try:
        max_phrases = int(
            args.max_phrases
            if args.max_phrases is not None
            else os.environ.get("DICTIONARY_MAX_PHRASES", "200")
        )
    except ValueError:
        max_phrases = 200

    if not source.is_file():
        print(f"Source dictionary not found: {source}", file=sys.stderr)
        return 1

    path = build_resulting_dictionary(source, output, max_phrases=max_phrases)
    print(f"Wrote {path} ({max_phrases=})")
    return 0


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
