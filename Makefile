# graphrag-citations — common dev tasks

.PHONY: help install install-dev install-real test smoke api ui clean format lint typecheck deploy-hf

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Install runtime deps only
	pip install -e .

install-dev: ## Install dev deps (pytest, ruff, mypy, jupyter, ui)
	pip install -e ".[dev,ui]"

install-real: ## Install real-model extras (Qdrant, Neo4j)
	pip install -e ".[real-models]"

test: ## Run pytest
	pytest tests/ -v

smoke: ## End-to-end smoke: corpus → graph → multi-hop QA → claim verification
	python scripts/run_graphrag_smoke.py

api: ## Run FastAPI dev server
	uvicorn graphrag.api.main:app --reload

ui: ## Run Streamlit dashboard
	streamlit run dashboard/app.py

format: ## Auto-format with ruff
	ruff format src tests scripts dashboard

lint: ## Lint with ruff
	ruff check src tests scripts dashboard

typecheck: ## Type-check with mypy
	mypy src

deploy-hf: ## Print HF Spaces deployment instructions
	@cat DEPLOYMENT.md

clean: ## Remove build/cache artifacts
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
