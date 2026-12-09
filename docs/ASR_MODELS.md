# ASR models

Priority, language eligibility, dictionary formats, local vs Modal, and the
**ASR → translate** split.

## Operator flow

1. `make dict` — build shared phrases (`dictionaries/budo_phrases.json`)
2. `make asr` — media → ASR langs|autodetect → dictionary → `*.origin.srt` + `*.stats.json`
3. `make translate` — pick stats / SRT / any text → targets → `*.{lang}.srt` or `.txt`

ASR and translation are separate commands with independent runtimes/models.

## Language policy (ASR)

| Concept | Behavior |
|---------|----------|
| Catalog | Union of languages any registered (non-Google) model supports |
| Suggested ASR multi-select | `ASR_LANGUAGES` (default `en,fr,ru,uk,ja`) |
| Explicit langs | Model must support **all** selected codes |
| Autodetect | Priority among models with multilingual / LID |

### Coverage vs suggested set `en,fr,ru,uk,ja`

| Model | Full set? | Notes |
|-------|-----------|--------|
| Cohere Transcribe 2 | No | Missing `ru`, `uk`; **no** custom vocab |
| Qwen3-ASR 1.7B | No | No `uk` on open weights |
| IBM Granite Speech 5.0 2B | No | Missing `ru`, `uk` |
| Whisper large-v3 | **Yes** | Working local path |
| Google STT | **Yes** | Via `ASR_MODEL=google-stt` |

### Priority

1. `cohere-transcribe-2` (stub — skipped until implemented)
2. `qwen3-asr-1.7b` (stub)
3. `granite-speech-5.0-2b` (stub)
4. `whisper-large-v3`

## Dictionary

```
dictionary-sources/ → make dict → dictionaries/budo_phrases.json
                                      ↓ at ASR time for selected model
                                 in-memory model payload
```

- Cohere: vocabulary ignored (logged); empty bias
- Whisper: `initial_prompt` + `hotwords`
- Qwen: `prompt_context`
- Granite: `keywords`
- Google: `phrase_set`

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
```

`auto` → local if NVIDIA GPU else Modal. Tokens: `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET`. Deploy: `make asr-deploy`.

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
