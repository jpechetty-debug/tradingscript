PYTHON ?= python

.PHONY: up migrate test lint replay-smoke
up:
	docker compose up -d --build

migrate:
	docker compose run --rm migrate

test:
	$(PYTHON) -m pytest services/backend/tests
	npm --prefix apps/web test

lint:
	$(PYTHON) -m ruff check services/backend
	npm --prefix apps/web run typecheck

replay-smoke:
	$(PYTHON) -m services.backend.smoke
