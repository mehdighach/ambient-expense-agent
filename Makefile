# Makefile for Expense Approval Agent

.PHONY: install playground test lint

install:
	uv sync

playground:
	agents-cli playground

test:
	uv run pytest tests/unit tests/integration

lint:
	agents-cli lint --fix

start-service:
	uv run python -m expense_agent.fast_api_app

generate-traces:
	uv run python tests/eval/generate_traces.py

grade:
	GOOGLE_APPLICATION_CREDENTIALS=tests/eval/mock_credentials.json GOOGLE_CLOUD_PROJECT=mock-project-id uv run agents-cli eval grade --traces artifacts/traces/generated_traces.json --config tests/eval/eval_config.yaml

