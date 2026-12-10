SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

MEDIA_DIR := media
SERVICE := whisper-subs

.PHONY: up down restart asr translate dict asr-deploy help git-init

help:
	@echo "Targets:"
	@echo "  make up          - build and start the container"
	@echo "  make down        - stop and remove the container"
	@echo "  make restart     - down + up (rebuild)"
	@echo "  make dict        - build shared phrases dictionary from dictionary-sources/"
	@echo "  make asr         - interactive ASR → origin.srt + stats.json"
	@echo "  make translate   - interactive translate from stats/SRT/any text"
	@echo "  make asr-deploy  - deploy Modal ASR (one container/image per model)"
	@echo "                     MODEL=whisper-large-v3  or  LIST=1"
	@echo "  make git-init    - create a local git repo (main) and stage files"
	@echo
	@echo "Dirs: media/  dictionary-sources/  audio/  subtitles/  dictionaries/"
	@echo "Docs: README.md  QUICKSTART.md  docs/ASR_MODELS.md  docs/CONVENTIONS.md"

git-init:
	@if [ -d .git ]; then \
		echo "Already a git repository."; \
		git status -sb; \
		exit 0; \
	fi
	git init -b main
	git add -A
	git status --short
	@echo
	@echo "Review the staged files above, then create the first commit with:"
	@echo "  git commit -m \"Initial commit\""
	@echo
	@echo "(.env, secrets/, media/, dictionary-sources/, audio/, subtitles/ are ignored)"

up:
	docker compose up -d --build

down:
	docker compose down

restart: down up

dict:
	@if ! docker compose ps --status running --services 2>/dev/null | grep -qx '$(SERVICE)'; then \
		echo "Container is not running. Start it with: make up"; \
		exit 1; \
	fi
	docker compose exec $(SERVICE) python -m app.build_dictionary

asr:
	@if ! docker compose ps --status running --services 2>/dev/null | grep -qx '$(SERVICE)'; then \
		echo "Container is not running. Start it with: make up"; \
		exit 1; \
	fi
	docker compose exec -it $(SERVICE) python -m app.cli asr --interactive

translate:
	@if ! docker compose ps --status running --services 2>/dev/null | grep -qx '$(SERVICE)'; then \
		echo "Container is not running. Start it with: make up"; \
		exit 1; \
	fi
	docker compose exec -it $(SERVICE) python -m app.cli translate --interactive

asr-deploy:
	@if ! docker compose ps --status running --services 2>/dev/null | grep -qx '$(SERVICE)'; then \
		echo "Container is not running. Start it with: make up"; \
		exit 1; \
	fi
	@set -a; [ -f .env ] && . ./.env; set +a; \
	if [ -n "$${LIST:-}" ]; then \
		docker compose exec $(SERVICE) python -m app.asr.deploy --list; \
		exit 0; \
	fi; \
	if [ -z "$${MODAL_TOKEN_ID:-}" ] || [ -z "$${MODAL_TOKEN_SECRET:-}" ]; then \
		echo "Set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET in .env first."; \
		exit 1; \
	fi; \
	if [ -n "$${MODEL:-}" ]; then \
		docker compose exec $(SERVICE) python -m app.asr.deploy --model "$${MODEL}"; \
	else \
		docker compose exec $(SERVICE) python -m app.asr.deploy; \
	fi
