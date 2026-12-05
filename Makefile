PYTHON ?= python
IMAGE_NAME ?= yubi-illiquid-bond-valuation:latest

.PHONY: run test lint build docker-run clean

run:
	$(PYTHON) -m src.cli run

test:
	$(PYTHON) -m pytest -v

lint:
	$(PYTHON) -m ruff check src tests

build:
	docker build -t $(IMAGE_NAME) .

docker-run: build
	docker run --rm -v "$(PWD)/outputs:/app/outputs" $(IMAGE_NAME)

clean:
	rm -rf __pycache__ .pytest_cache .ruff_cache src/__pycache__ src/*/__pycache__ tests/__pycache__
	rm -rf outputs/plots outputs/artifacts outputs/*.json outputs/*.md outputs/*.csv outputs/*.html
