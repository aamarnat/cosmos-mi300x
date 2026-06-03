# =============================================================================
# Cosmos MI300x Benchmark — Makefile
# =============================================================================

MODEL_DIR  ?= ./models/Cosmos-Predict2.5-14B
OUTPUT_DIR ?= ./output
PRECISION  ?= both

.PHONY: help build benchmark benchmark-with-build report download-model clean

# Default target
help:
	@echo ""
	@echo "Cosmos MI300x Benchmark — available targets"
	@echo "============================================"
	@echo ""
	@echo "Targets:"
	@echo "  help                 Show this help message (default)"
	@echo "  build                Build the Docker image"
	@echo "  benchmark            Run benchmark (skips Docker build)"
	@echo "  benchmark-with-build Run benchmark (includes Docker build)"
	@echo "  report               Generate benchmark report from existing output"
	@echo "  download-model       Download model weights from Hugging Face"
	@echo "  clean                Remove the output directory"
	@echo ""
	@echo "Variables (override with make VAR=value):"
	@echo "  MODEL_DIR            Path to model weights  (default: ./models/Cosmos-Predict2.5-14B)"
	@echo "  OUTPUT_DIR           Output directory        (default: ./output)"
	@echo "  PRECISION            Precision mode          (default: both)  [fp16 | bf16 | both]"
	@echo ""

build:
	docker build --progress=plain -t cosmos-mi300x:latest -f Dockerfile .

benchmark:
	./run_benchmark.sh --model-dir "$(MODEL_DIR)" --output-dir "$(OUTPUT_DIR)" --precision "$(PRECISION)" --skip-build

benchmark-with-build:
	./run_benchmark.sh --model-dir "$(MODEL_DIR)" --output-dir "$(OUTPUT_DIR)" --precision "$(PRECISION)"

report:
	docker run --rm \
		-v "$(shell pwd)/$(OUTPUT_DIR):/output" \
		-v "$(shell pwd)/scripts:/workspace/scripts:ro" \
		cosmos-mi300x:latest \
		python /workspace/scripts/generate_report.py
	cp "$(OUTPUT_DIR)/benchmark_report.md" . 2>/dev/null || true

download-model:
	pip install huggingface_hub
	huggingface-cli download nvidia/Cosmos-Predict2.5-14B --local-dir "$(MODEL_DIR)" --repo-type model

clean:
	rm -rf "$(OUTPUT_DIR)"
