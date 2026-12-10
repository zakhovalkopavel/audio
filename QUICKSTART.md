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
# → subtitles/<stem>.<model>.<YYYYMMDD-HHMMSS>.origin.srt   (kept)
# → subtitles/<stem>.<model>.<YYYYMMDD-HHMMSS>.stats.json  (kept)
# → subtitles/<stem>.origin.srt + <stem>.stats.json         (latest aliases)

make translate
# pick a versioned or latest stats/SRT/text + targets
# → subtitles/<same-stem>.{en,fr,ru}.srt   (or .txt for plain text input)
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
# modal client is in the image (MODAL_VERSION in .env) — rebuild after pin changes:
make restart

# set MODAL_TOKEN_ID / MODAL_TOKEN_SECRET in .env, then:
make asr-deploy                      # all Modal model containers
make asr-deploy LIST=1               # list model → Modal class
make asr-deploy MODEL=whisper-large-v3
```

`make asr` prompts: media → languages → **dictionary** (size shown) → **model** (`dict=yes/no`; dict reorders auto) → **runtime**. Missing Modal images are auto-deployed during ASR when tokens are set. Interrupted runs resume from a checkpoint when you repeat the same options; a finished run with the same options reports “already finished”.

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
