SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

MEDIA_DIR := media
SERVICE := whisper-subs

.PHONY: up down subs dict help git-init

help:
	@echo "Targets:"
	@echo "  make up       - build and start the container"
	@echo "  make down     - stop and remove the container"
	@echo "  make dict     - build resulting dictionary from dictionary-sources/"
	@echo "  make subs     - list videos in media/ and process one"
	@echo "  make git-init - create a local git repo (main) and stage files"
	@echo
	@echo "Dirs: media/  dictionary-sources/  audio/  subtitles/  dictionaries/"
	@echo "Docs: README.md  QUICKSTART.md  docs/CONVENTIONS.md  AGENTS.md"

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

dict:
	@if ! docker compose ps --status running --services 2>/dev/null | grep -qx '$(SERVICE)'; then \
		echo "Container is not running. Start it with: make up"; \
		exit 1; \
	fi
	docker compose exec $(SERVICE) python -m app.build_dictionary

subs:
	@if ! docker compose ps --status running --services 2>/dev/null | grep -qx '$(SERVICE)'; then \
		echo "Container is not running. Start it with: make up"; \
		exit 1; \
	fi; \
	mapfile -t files < <(find $(MEDIA_DIR) -maxdepth 1 -type f \
		\( -iname '*.mp4' -o -iname '*.mkv' -o -iname '*.avi' \
		   -o -iname '*.mov' -o -iname '*.webm' -o -iname '*.m4v' \
		   -o -iname '*.mpeg' -o -iname '*.mpg' -o -iname '*.wav' \
		   -o -iname '*.mp3' -o -iname '*.m4a' -o -iname '*.flac' \) \
		| sort); \
	if [ $${#files[@]} -eq 0 ]; then \
		echo "No media files found in $(MEDIA_DIR)/"; \
		echo "Drop a video (or audio) file there, then run make subs again."; \
		exit 1; \
	fi; \
	echo "Media in $(MEDIA_DIR)/:"; \
	i=1; \
	for f in "$${files[@]}"; do \
		printf "  %2d) %s\n" "$$i" "$${f#$(MEDIA_DIR)/}"; \
		i=$$((i + 1)); \
	done; \
	echo; \
	printf "Choose a file [1-%s]: " "$${#files[@]}"; \
	read -r choice; \
	if ! [[ "$$choice" =~ ^[0-9]+$$ ]] \
		|| [ "$$choice" -lt 1 ] \
		|| [ "$$choice" -gt $${#files[@]} ]; then \
		echo "Invalid choice."; \
		exit 1; \
	fi; \
	selected="$${files[$$((choice - 1))]}"; \
	basename="$${selected#$(MEDIA_DIR)/}"; \
	echo "Processing $$basename …"; \
	docker compose exec $(SERVICE) python -m app.cli "/media/$$basename"
