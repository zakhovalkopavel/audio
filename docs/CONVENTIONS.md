# Project Conventions

**Status:** Mandatory for this repo

## 1. Configuration

Follow [`ENV_ONLY_POLICY.md`](./ENV_ONLY_POLICY.md). Versions and secrets only in `.env`.

## 2. Layout

```
app/                   Python package (CLI + pipeline modules)
app/asr/               Model registry, backend, Modal, workers
media/                 Input videos / audio (gitignored)
dictionary-sources/    Origin vocabulary dumps (gitignored)
dictionaries/          Per-model resulting dictionaries (tracked)
audio/                 Extracted WAV files (gitignored)
subtitles/             SRT + stats outputs (gitignored)
secrets/               Local credentials (gitignored)
docs/                  Project conventions
```

| Directory | Contents | Git |
|-----------|----------|-----|
| `media/` | Source media | ignored |
| `dictionary-sources/` | Origin term dumps (e.g. SQL export JSON) | ignored |
| `dictionaries/` | Per-model ASR dictionaries | **tracked** |
| `audio/` | Extracted audio from media | ignored |
| `subtitles/` | `.srt` / `.stats.json` | ignored |

Build shared phrases: `make dict`. ASR converts to the selected model at run time
(see [`ASR_MODELS.md`](./ASR_MODELS.md)). Recognition and translation are separate
commands (`make asr`, `make translate`).

- One clear job per module (`extract`, `asr/*`, `translate*`, `srt`, `dictionary*`, `interactive`, `cli`)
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

- Day-to-day: `make up` / `make down` / `make restart` / `make dict` / `make asr` / `make translate`
- Modal deploy: `make asr-deploy`
- Prefer documenting a Make target over ad-hoc Compose commands

## 5. Docs

- `README.md` — what the project is and how to run it
- `QUICKSTART.md` — short command cheatsheet
- `ASR_MODELS.md` — ASR priority, languages, dictionaries, Modal, translate split
- Keep docs short; link instead of duplicating
