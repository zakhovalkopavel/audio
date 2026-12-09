# Environment-Only Configuration Policy

**Status:** Enforced

## Rule

All configuration (versions, model IDs, paths, API keys, feature flags) MUST live in:

- `.env` — local/active values (**gitignored**)
- `.env.example` — complete template of every variable (**committed**)

`Dockerfile` and `docker-compose.yml` may only **reference** `${VAR}` / `ARG VAR`.
They must not invent defaults with `${VAR:-default}` or hard-coded version pins
that are missing from `.env.example`.

## Why

1. One place to audit versions and secrets
2. Compose/Dockerfile stay boring and reviewable
3. Agents and humans do not guess hidden defaults

## Secrets

- Put API keys in `.env` or files under `secrets/` (gitignored)
- Never commit `.env`, `*-credentials.json`, or raw keys
- Document the variable name in `.env.example` with an empty value
