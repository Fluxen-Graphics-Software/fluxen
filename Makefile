CARGO ?= cargo

.DEFAULT_GOAL := help

.PHONY: help build release run test test-gpu-required bench bench-scientific-distance bench-object-marker bench-object-marker-stages bench-panorama-scaling examples-quality check-external-consumer fmt fmt-check lint doc clean ci

help: ## Show this help
	@grep -hE '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk -F':.*?## ' '{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

build: ## Build the whole workspace in debug mode
	$(CARGO) build --workspace --all-targets

release: ## Build the whole workspace with optimizations
	$(CARGO) build --workspace --release

run: ## Run the CLI (make run ARGS="input.mp4 -o out.mp4")
	$(CARGO) run -p motionforge-cli -- $(ARGS)

test: ## Run all tests
	$(CARGO) test --workspace --all-targets

test-gpu-required: ## Run wgpu tests with an adapter required
	MOTIONFORGE_REQUIRE_GPU=1 $(CARGO) test -p motionforge-wgpu --all-targets

bench: ## Run the reproducible wgpu processing benchmark
	$(CARGO) run -p motionforge-benchmarks --release

bench-scientific-distance: ## Benchmark scientific Euclidean distance transform scaling
	$(CARGO) run -p motionforge-benchmarks --release --bin scientific_distance_transform

bench-object-marker: ## Benchmark complete GPU Object Marker workloads
	WGPU_BACKEND=metal MOTIONFORGE_REQUIRE_GPU=1 $(CARGO) run -p motionforge-benchmarks --release --bin object_marker_pipeline

bench-object-marker-stages: ## Profile isolated GPU Object Marker component and watershed stages
	WGPU_BACKEND=metal MOTIONFORGE_REQUIRE_GPU=1 $(CARGO) run -p motionforge-benchmarks --release --bin object_marker_stages

bench-panorama-scaling: ## Benchmark GPU panorama scaling by source count
	MOTIONFORGE_REQUIRE_GPU=1 $(CARGO) run -p motionforge-benchmarks --release --bin panorama_scaling

examples-quality: ## Run every example and verify effect-specific pixel behavior
	@set -e; for example in blur sobel color color-management post-correction custom-shader volume lut temporal-blend blend motion warp tiles optical-flare exr temporal-effects descriptors vfr runtime video-pipeline low-level-graph custom-processor classic-processing morphology object-marker multifocus panorama gpu-storage allocation-plan gpu-watershed scientific-segmentation scientific-dataset scientific-formats scientific-chunked scientific-workflow onnx-segmentation; do \
		$(CARGO) run -p motionforge-examples --bin $$example; \
		done
	$(CARGO) run -p motionforge-examples --bin temporal-graph
	$(CARGO) run -p motionforge-examples --bin verify-examples

check-external-consumer: ## Check public facade use from a fresh consumer crate
	./scripts/check-external-consumer.sh

fmt: ## Format the workspace
	$(CARGO) fmt --all

fmt-check: ## Check formatting without writing changes
	$(CARGO) fmt --all -- --check

lint: ## Run clippy, warnings are errors
	$(CARGO) clippy --workspace --all-targets -- -D warnings

doc: ## Build and open the API documentation
	$(CARGO) doc --workspace --no-deps --open

clean: ## Remove build artifacts
	$(CARGO) clean

ci: fmt-check lint test examples-quality check-external-consumer ## Everything CI runs
