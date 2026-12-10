# ASR models

Priority, language eligibility, dictionary formats, local vs Modal, and the
**ASR → translate** split.

## Operator flow

1. `make dict` — build shared phrases (`dictionaries/budo_phrases.json`)
2. `make asr` — media → ASR langs|autodetect → **dictionary** → **model** → **runtime**  
   Writes a **versioned** pair (kept forever) plus unversioned “latest” aliases:
   - `subtitles/<media>.<model>.<YYYYMMDD-HHMMSS>.origin.srt`
   - `subtitles/<media>.<model>.<YYYYMMDD-HHMMSS>.stats.json`
   - `subtitles/<media>.origin.srt` / `<media>.stats.json` (latest run only)  
   Same model re-runs get a new datetime; different models never overwrite each other.  
   If Modal image is missing, ASR **auto-deploys** it (needs `MODAL_TOKEN_*`).  
   After **each** VAD/Modal chunk, results are appended to the versioned
   `origin.srt` / `stats.json` (and latest aliases); progress also lives in
   `subtitles/<media>.<model>.asr.ckpt.json`.  
   Interrupt (Ctrl+C) → re-run with the **same** options to resume; if that run already
   completed, ASR prints “already finished” and exits.
3. `make translate` — pick a versioned or latest stats/SRT/text → `*.{lang}.srt` / `.txt`  
   (stem follows the chosen input, so versioned ASR → versioned translate outputs)

ASR and translation are separate commands with independent runtimes/models.

Interactive ASR also lets you pick a concrete model (`auto` or id) and runtime (`auto|local|modal`).

## Language policy (ASR)

| Concept | Behavior |
|---------|----------|
| Catalog | Union of languages any registered (non-Google) model supports |
| Suggested ASR multi-select | `ASR_LANGUAGES` (default `en,fr,ru,uk,ja`) |
| Explicit langs | Auto-pick requires **all** codes. **Forced** model: if it lacks the **main** language (first in the list), auto-switch to the best eligible model; other missing codes are skipped or autodetect |
| Autodetect | Priority among models with multilingual / LID |

### Coverage vs suggested set `en,fr,ru,uk,ja`

| Model | Full set? | Notes |
|-------|-----------|--------|
| Cohere Transcribe 2 | No | Missing `ru`, `uk`; **no** custom vocab |
| Qwen3-ASR 1.7B | No | No `uk` on open weights; **ready** (Modal / local GPU via `qwen-asr`) |
| IBM Granite Speech 5.0 2B | No | Missing `ru`, `uk` |
| Whisper large-v3 | **Yes** | Working local path |
| Google STT | **Yes** | Via `ASR_MODEL=google-stt` |

### Priority

1. `cohere-transcribe-2` (stub — skipped until implemented)
2. `qwen3-asr-1.7b` (**ready** — `qwen-asr` + ForcedAligner timestamps)
3. `granite-speech-5.0-2b` (stub)
4. `whisper-large-v3`

### Audio limits (verified at ASR time)

| Model | Max / request | Preferred inference chunk | Notes |
|-------|---------------|---------------------------|--------|
| Cohere Transcribe 2 | **25 MB** | — | Split uploads over 25MB |
| Qwen3-ASR 1.7B | **1200 s** | 1200 s | Chunk longer audio |
| Granite Speech 5.0 2B | **~120 s** | 120 s | ~2 min segments |
| Whisper large-v3 | Modal transfer ≤200 MB | **~30 s** VAD | Local always VAD-chunks |
| Google STT | **~60 s** sync | **~50 s** | Already chunked in worker |

If the WAV exceeds the selected model’s request caps, ASR logs the breach and
**VAD-chunks** Modal transfers: speech fragments separated by pauses (variable
length, capped by the model window)—not fixed clock cuts mid-phrase.

Local Whisper already uses the same VAD approach for inference. Google sync
API still uses ~50s PCM windows (API constraint); phrase cuts there are coarser.

## Dictionary

```
dictionary-sources/ → make dict → dictionaries/budo_phrases.json
   (phrases + entries[{phrase,count,origin}] + scoring; no model truncation)
                                      ↓ at ASR time for selected model
                                 fit to DictLimits using count / quantiles
                                      ↓
                                 in-memory model payload
```

Shared build keeps **all** Latin phrases (diacritic duplicates like
Aikidō/Aikidô fold to one Hepburn form). Each entry’s `count` is source
occurrence (or a high synthetic count for curated/Wikipedia phrases; single-word
curated gets +1 over multi-word). Truncation happens **only** when building the
selected model’s context (`load_model_dictionary`), ordered by count then
word-count (single words before multi-word phrases) and
`DICTIONARY_FIT_QUANTILE` (default `p50`): prefer terms ≥ that quantile, then
fill the remaining budget.

| Model | Dict format | Runtime budget (`DictLimits`) |
|-------|-------------|-------------------------------|
| Cohere | none | ignored |
| Whisper | `initial_prompt` + `hotwords` | ~280 prompt chars (+ hotwords builder cap) |
| Qwen | `prompt_context` | ≤10 000 tokens (~context) |
| Granite | `keywords` | ≤2000 phrases |
| Google | `phrase_set` | ≤500 phrases |

Optional cache of all formats: `python -m app.build_dictionary --all-models`.

## Translate

| Input | Source language | Output |
|-------|-----------------|--------|
| `*.stats.json` | per-segment from ASR | `*.{lang}.srt` |
| `*.srt` | LID per cue (or `--source-lang`) | `*.{lang}.srt` |
| other text | LID per paragraph (or override) | `*.{lang}.txt` |

- Units may differ in language; do not assume one source lang for the file.
- Shared dictionary phrases are **protected** during NLLB (placeholder → translate → restore) so domain terms keep their spelling.
- Translation runtime is independent of ASR (local NLLB today).

## Runtime: local vs Modal (ASR)

```env
ASR_RUNTIME=auto   # auto | local | modal
ASR_MODAL_APP=audio-asr
ASR_MODAL_GPU=T4
```

`auto` → **local** if this host has an NVIDIA GPU, else **Modal** (cloud GPU).
Modal is not “CPU Modal” — it is the remote GPU path when the host has no GPU.

### Modal: one container per model

Each Modal-capable model has its **own class and image** in `app/asr/modal_app.py`
(Whisper / Qwen / Granite / Cohere). Google STT is API-only (no Modal class).

```bash
make asr-deploy              # deploy all model containers in the app
make asr-deploy LIST=1       # list Modal model ids / class names
make asr-deploy MODEL=whisper-large-v3
```

Tokens: `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET`.

## Code layout

```
app/
  device.py
  interactive.py
  dictionary_formats.py
  lang_detect.py
  term_protect.py
  translate_input.py
  asr/{registry,backend,modal_app,workers}/
  cli.py          # subcommands: asr | translate
```
