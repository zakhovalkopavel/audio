# Quickstart

> Full context → **[README.md](README.md)** · Rules → **[docs/CONVENTIONS.md](docs/CONVENTIONS.md)**

## Start / stop

```bash
make up          # build + start container
make down        # stop + remove
make help        # list targets
```

## Dictionary

```bash
# Put origin dump in dictionary-sources/ (not committed)
# then build the model-ready file into dictionaries/ (committed)
make dict
```

## Subtitles

```bash
cp /path/to/talk.mp4 media/
make subs
# → audio/<stem>.wav
# → subtitles/<stem>.{en,fr,ru}.srt
# → subtitles/<stem>.stats.json
```

## Directories

| Path | Role |
|------|------|
| `media/` | Input videos |
| `dictionary-sources/` | Origin vocabulary (gitignored) |
| `dictionaries/` | Resulting ASR dictionary (tracked) |
| `audio/` | Extracted WAV |
| `subtitles/` | SRT + stats |
| `secrets/` | Optional Google credentials |

```bash
ASR_BACKEND=google   # or whisper
GOOGLE_API_KEY=…
```

## Git

```bash
make git-init
git commit -m "…"
```
