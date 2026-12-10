# Audio subtitles

Docker Compose pipeline: put a video in `media/`, run ASR, then translate.

**Stack:** ffmpeg · prioritized ASR · NLLB translation · Make/Compose · optional Modal GPU

| Doc | Purpose |
|-----|---------|
| [`QUICKSTART.md`](QUICKSTART.md) | Command cheatsheet |
| [`docs/ASR_MODELS.md`](docs/ASR_MODELS.md) | Model priority, languages, dict formats, Modal |
| [`docs/CONVENTIONS.md`](docs/CONVENTIONS.md) | Project rules |
| [`docs/ENV_ONLY_POLICY.md`](docs/ENV_ONLY_POLICY.md) | All config in `.env` |
| [`AGENTS.md`](AGENTS.md) | Rules for AI agents |

## Quick start

```bash
cp .env.example .env
cp /path/to/japanese_terms_updated.json dictionary-sources/
make up
make dict                # → dictionaries/budo_phrases.json (shared intermediate)

cp /path/to/talk.mp4 media/
make asr                 # → audio/*.wav + subtitles/*.origin.srt + *.stats.json
make translate           # → subtitles/*.{en,fr,ru}.srt (pick targets)
make down
```

| Make target | What it does |
|-------------|--------------|
| `make up` | Build image and start the container |
| `make down` | Stop and remove the container |
| `make restart` | `down` then `up` (rebuild) |
| `make dict` | Build shared phrases file under `dictionaries/` |
| `make asr` | Interactive recognition only |
| `make translate` | Interactive translate (stats / SRT / any text) |
| `make asr-deploy` | Deploy Modal ASR (one container/image per model) |
| `make help` | List targets |

## Directories

| Directory | Role | Git |
|-----------|------|-----|
| `media/` | Input videos / audio | ignored |
| `dictionary-sources/` | Origin term dumps | ignored |
| `dictionaries/` | Shared phrases for ASR + MT term protect | **tracked** |
| `audio/` | Extracted WAV | ignored |
| `subtitles/` | Origin SRT, stats, translated outputs | ignored |
| `secrets/` | Credentials | ignored |

## Dictionary

`make dict` builds one shared intermediate (`DICTIONARY_PATH`, default `budo_phrases.json`).
At ASR time that file is converted **in memory** to the selected model’s format.
Cohere has no custom vocab — phrases are ignored with a log line.

## ASR then translate

1. **ASR** — multilingual origin cues + per-segment language in stats  
2. **Translate** — per-unit source language (from stats or LID); dictionary terms protected so foreign/domain words are not rewritten  

```env
ASR_RUNTIME=local
ASR_LANGUAGES=en,fr,ru,uk,ja
TRANSLATE_TO=en,fr,ru
WHISPER_MODEL=large-v3
DICTIONARY_PATH=/dictionaries/budo_phrases.json
```

Details: [`docs/ASR_MODELS.md`](docs/ASR_MODELS.md).

```bash
docker compose exec whisper-subs python -m app.cli asr /media/talk.mp4 \
  --languages en,fr,uk,ja --dictionary /dictionaries/budo_phrases.json

docker compose exec whisper-subs python -m app.cli translate /subtitles/talk.stats.json \
  --translate-to en,fr,ru --dictionary /dictionaries/budo_phrases.json
```

## Notes

- `.env` is gitignored; keep keys out of git
- After changing package pins in `.env`, run `make up` (rebuilds)
