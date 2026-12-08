# AuraSync — tareas de desarrollo
.DEFAULT_GOAL := help
PYTHON ?= python3
PORT   ?= 8000
SPACE  ?= Samael-00/AuraSync

.PHONY: help install install-dev dev run url test test-real lint format clean docker-build docker-up docker-down smoke space

help: ## Muestra esta ayuda
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Instala dependencias de ejecución (incluye torch + demucs)
	$(PYTHON) -m pip install -r requirements.txt

install-dev: ## Instala dependencias de desarrollo (ligeras, sin torch)
	$(PYTHON) -m pip install -r requirements-ci.txt

dev: ## Arranca el servidor con recarga (escucha en 0.0.0.0: emulador y móvil)
	AURASYNC_ENGINE=mock $(PYTHON) -m uvicorn backend.app.main:app --reload --host 0.0.0.0 --port $(PORT)

url: ## Muestra las URL para conectar la app Android
	$(PYTHON) scripts/show_urls.py --port $(PORT)

run: ## Arranca el servidor con el motor Demucs real
	$(PYTHON) -m uvicorn backend.app.main:app --host 0.0.0.0 --port $(PORT)

test: ## Ejecuta la suite de tests (motor mock, sin descargar modelos)
	AURASYNC_ENGINE=mock $(PYTHON) -m pytest --cov=backend --cov-report=term-missing

lint: ## Comprueba estilo y errores comunes
	ruff check .
	ruff format --check .

format: ## Formatea el código automáticamente
	ruff check --fix .
	ruff format .

smoke: ## Prueba end-to-end contra el servidor en marcha
	$(PYTHON) scripts/smoke_test.py

space: ## Prepara (y sube, si hay HF_TOKEN) el Space de Hugging Face
	$(PYTHON) scripts/deploy_hf_space.py --repo $(SPACE)

docker-build: ## Construye la imagen Docker
	docker build -t aurasync-backend:latest .

docker-up: ## Levanta el stack con docker compose
	docker compose up --build -d

docker-down: ## Detiene el stack
	docker compose down

clean: ## Limpia cachés y artefactos
	rm -rf .pytest_cache .ruff_cache .coverage coverage.xml htmlcov smoke-output stems
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
