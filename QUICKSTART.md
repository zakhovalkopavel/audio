# Quickstart

> Full context → **[README.md](README.md)** · ASR → **[docs/ASR_MODELS.md](docs/ASR_MODELS.md)** · Rules → **[docs/CONVENTIONS.md](docs/CONVENTIONS.md)**

## Start / stop

```bash
make up          # build + start container
make down        # stop + remove
make restart     # down + up (rebuild)
make help        # list targets
```

## Dictionary

```bash
# Put origin dump in dictionary-sources/ (not committed)
make dict
# → dictionaries/budo_phrases.json  (shared intermediate)
# Optional: python -m app.build_dictionary --all-models
```

## Recognition then translation

```bash
cp /path/to/talk.mp4 media/
make asr
# → audio/<stem>.wav
# → subtitles/<stem>.origin.srt
# → subtitles/<stem>.stats.json

make translate
# pick stats / SRT / any text + targets
# → subtitles/<stem>.{en,fr,ru}.srt   (or .txt for plain text input)
```

Non-interactive:

```bash
docker compose exec whisper-subs python -m app.cli asr /media/talk.mp4 \
  --languages en,fr,ru,uk,ja \
  --dictionary /dictionaries/budo_phrases.json

docker compose exec whisper-subs python -m app.cli translate /subtitles/talk.stats.json \
  --translate-to en,fr,ru \
  --dictionary /dictionaries/budo_phrases.json
```

Translate also accepts any `.srt` or plain text file (per-unit language detect).

## Runtime

```env
ASR_RUNTIME=local
ASR_LANGUAGES=en,fr,ru,uk,ja
TRANSLATE_TO=en,fr,ru
WHISPER_MODEL=large-v3
```

```bash
make asr-deploy           # needs MODAL_TOKEN_ID / MODAL_TOKEN_SECRET
```

## Directories

| Path | Role |
|------|------|
| `media/` | Input videos |
| `dictionary-sources/` | Origin vocabulary (gitignored) |
| `dictionaries/` | Shared phrases (tracked) |
| `audio/` | Extracted WAV |
| `subtitles/` | Origin + translated outputs |
| `secrets/` | Optional credentials |

## Git

```bash
make git-init
git commit -m "…"
```
