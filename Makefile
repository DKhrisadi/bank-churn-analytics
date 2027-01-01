.PHONY: install scrape lakehouse experiment ai-eval export-web test lint api web-dev web-build all

install:
	uv sync --python 3.12

scrape:
	.venv/bin/python -m churnguard.cli scrape

lakehouse:
	.venv/bin/python -m churnguard.cli lakehouse

experiment:
	.venv/bin/python -m churnguard.cli experiment

ai-eval:
	.venv/bin/python -m churnguard.cli ai-eval

export-web:
	.venv/bin/python -m churnguard.cli export-web

test:
	.venv/bin/pytest -v tests/

lint:
	.venv/bin/ruff check src/ tests/

api:
	.venv/bin/uvicorn churnguard.api.app:app --host 0.0.0.0 --port 8000 --reload

web-dev:
	cd web && npm run dev

web-build:
	cd web && npm run build

all: scrape lakehouse experiment ai-eval export-web test web-build
