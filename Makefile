# IMAGE: The Docker image name and tag to build/run. Must be a pinned tag or digest.
IMAGE ?= cosmos-rocm:6.1.2

# HF_CACHE: Path to the Hugging Face model cache on the host, mounted into the container.
#           Defaults to the standard HF cache location under the current user's home directory.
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
