# Project Conventions

**Status:** Mandatory for this repo

## 1. Configuration

Follow [`ENV_ONLY_POLICY.md`](./ENV_ONLY_POLICY.md). Versions and secrets only in `.env`.

## 2. Layout

```
app/                   Python package (CLI + pipeline modules)
media/                 Input videos / audio (gitignored)
dictionary-sources/    Origin vocabulary dumps (gitignored)
dictionaries/          Model-ready resulting dictionaries (tracked)
audio/                 Extracted WAV files (gitignored)
subtitles/             SRT + stats outputs (gitignored)
secrets/               Local credentials (gitignored)
docs/                  Project conventions
```

| Directory | Contents | Git |
|-----------|----------|-----|
| `media/` | Source media | ignored |
| `dictionary-sources/` | Origin term dumps (e.g. SQL export JSON) | ignored |
| `dictionaries/` | Resulting phrases JSON for ASR | **tracked** |
| `audio/` | Extracted audio from media | ignored |
| `subtitles/` | `.srt` / `.stats.json` | ignored |

Build resulting dict: `make dict` (reads `DICTIONARY_SOURCE_PATH` → writes `DICTIONARY_PATH`).

- One clear job per module (`extract`, `transcribe`, `google_asr`, `translate`, `srt`, `dictionary`, `cli`)
- Split by responsibility when a file gets hard to reason about

## 3. Python

| Element | Convention |
|---------|------------|
| Files / functions | `snake_case` |
| Classes / dataclasses | `PascalCase` |
| Module constants | `UPPER_SNAKE_CASE` |
| Types | Annotate public functions |
| Private helpers | `_leading_underscore` |

## 4. Docker / Make

- Day-to-day: `make up` / `make down` / `make dict` / `make subs`
- Prefer documenting a Make target over ad-hoc Compose commands

## 5. Docs

- `README.md` — what the project is and how to run it
- `QUICKSTART.md` — short command cheatsheet
- Keep docs short; link instead of duplicating
