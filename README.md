# Audio subtitles (EN / FR / RU)

Docker Compose pipeline: put a video in `media/`, run the container, get
subtitles under `subtitles/` and extracted audio under `audio/`.

**Stack:** ffmpeg · Whisper **or** Google Speech-to-Text · NLLB translation · Make/Compose

| Doc | Purpose |
|-----|---------|
| [`QUICKSTART.md`](QUICKSTART.md) | Command cheatsheet |
| [`docs/CONVENTIONS.md`](docs/CONVENTIONS.md) | Project rules |
| [`docs/ENV_ONLY_POLICY.md`](docs/ENV_ONLY_POLICY.md) | All config in `.env` |
| [`AGENTS.md`](AGENTS.md) | Rules for AI agents |

## Quick start

```bash
cp .env.example .env
# Edit .env (ASR_BACKEND, keys, paths)

# Origin vocabulary (local only) → model-ready dictionary (git-tracked)
cp /path/to/japanese_terms_updated.json dictionary-sources/
make up
make dict

cp /path/to/talk.mp4 media/
make subs
make down
```

| Make target | What it does |
|-------------|--------------|
| `make up` | Build image and start the container |
| `make down` | Stop and remove the container |
| `make dict` | Build `dictionaries/` from `dictionary-sources/` |
| `make subs` | List `media/`, choose one, process |
| `make help` | List targets |

## Directories

| Directory | Role | Git |
|-----------|------|-----|
| `media/` | Input videos / audio | ignored |
| `dictionary-sources/` | Origin term dumps | ignored |
| `dictionaries/` | Resulting phrases for ASR | **tracked** |
| `audio/` | Extracted WAV | ignored |
| `subtitles/` | `.srt` + `.stats.json` | ignored |
| `secrets/` | Credentials | ignored |

## ASR backends

```env
ASR_BACKEND=google   # or whisper
DICTIONARY_SOURCE_PATH=/dictionary-sources/japanese_terms_updated.json
DICTIONARY_PATH=/dictionaries/budo_phrases.json
GOOGLE_API_KEY=
GOOGLE_SPEECH_LANGUAGE=fr-FR
```

`make dict` turns the source dump into `DICTIONARY_PATH`. ASR reads only the resulting file.

## Notes

- `.env` is gitignored; keep keys out of git
- Long Google jobs are chunked (~50s) so no GCS bucket is required
- After changing package pins in `.env`, run `make up` (rebuilds)
