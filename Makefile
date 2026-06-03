# IMAGE: Docker image name:tag to build and run (override with `make build IMAGE=...`)
IMAGE ?= cosmos-rocm:6.1.2
# HF_CACHE: Host path to HuggingFace cache directory, mounted into the container
HF_CACHE ?= $(HOME)/.cache/huggingface

.PHONY: build run test shell clean

build:
	docker build -t $(IMAGE) .

run:
	bash docker_run.sh python run_benchmark.py

test:
	bash docker_run.sh pytest tests/ -v

shell:
	bash docker_run.sh bash

clean:
	rm -rf outputs/*.mp4 outputs/*.json
	find . -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
