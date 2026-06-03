IMAGE ?= cosmos-rocm:latest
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
