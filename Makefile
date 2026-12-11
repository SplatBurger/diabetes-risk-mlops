.PHONY: help repro test run docker

help:            ## Affiche cette aide
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-8s %s\n", $$1, $$2}'

repro:           ## Rejoue le pipeline DVC
	dvc repro

test:            ## Lance les tests
	pytest -q

run:             ## Lance l'API en local
	uvicorn src.api:app --port 8000

docker:          ## Construit l'image Docker
	docker build -t diabetes-risk .
