# AGENTS.md — Rules for AI Agents

These rules are compulsory. Source of truth:

- [`docs/CONVENTIONS.md`](./docs/CONVENTIONS.md)
- [`docs/ENV_ONLY_POLICY.md`](./docs/ENV_ONLY_POLICY.md)

If anything here conflicts with those docs, **the docs win** — say so to the user.

## Workflow

1. Before changing config or versions, update `.env` **and** `.env.example` together.
2. Do not put defaults in `docker-compose.yml` / `Dockerfile` (`${VAR:-…}` forbidden).
3. Do not commit secrets (`.env`, credential files under `secrets/`).
4. Prefer existing module boundaries under `app/` over new catch-all files.
5. Prefer `make` targets for operator workflows (`up`, `down`, `dict`, `asr`, `translate`, `asr-deploy`).
6. Keep directory roles: `media/`, `dictionary-sources/`, `dictionaries/`, `audio/`, `subtitles/`.
7. Keep changes proportional to this subtitle pipeline (ffmpeg → ASR → origin SRT; separate translate).
8. ASR model selection, languages, and dictionary formats: [`docs/ASR_MODELS.md`](./docs/ASR_MODELS.md).


