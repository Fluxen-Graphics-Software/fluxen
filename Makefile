CARGO ?= cargo
PYTHON ?= python3
TEST_TIMEOUT_SECONDS ?= 1200
EXAMPLE_TIMEOUT_SECONDS ?= 300
COMMAND_TIMEOUT_SECONDS ?= 1800
CLI_MEDIA_TARGET ?= target
CLI_PNG_TARGET ?= target/cli-png
CLI_BUNDLE ?= target/cli-bundle
BOUNDED_COMMAND = $(PYTHON) scripts/run_with_timeout.py --timeout-seconds $(COMMAND_TIMEOUT_SECONDS) --

.DEFAULT_GOAL := help

.PHONY: help build release release-cli run test test-gpu-required test-workflow-tools bench bench-shuffle bench-blend-mask-fit bench-graph-parameters bench-exposure bench-scientific-distance bench-object-marker bench-object-marker-stages bench-panorama-scaling examples-quality check-external-consumer workflow-contract-check fmt fmt-check lint doc clean ci

.PHONY: architecture-check boundary-check review-lint ci-wiring test-plan test-affected test-fast test-full test-inventory test-budget test-timings test-probe test-ci

architecture-check: ## Validate IDEF records, source anchors and scoped contract checks
	$(BOUNDED_COMMAND) $(PYTHON) -B scripts/architecture_map.py

boundary-check: ## Check dependency boundaries and the identity baseline
	$(BOUNDED_COMMAND) $(PYTHON) -B scripts/boundary_audit.py --check

review-lint: ## Screen changed Rust and shader files or specify REVIEW_FILES
	$(BOUNDED_COMMAND) $(PYTHON) -B scripts/review_lint.py $(REVIEW_FLAGS) $(if $(REVIEW_FILES),$(REVIEW_FILES),$(if $(filter --files-from=-,$(REVIEW_FLAGS)),,--working-copy))

ci-wiring: ## Verify the sequential CI recipe and agent entry points
	$(BOUNDED_COMMAND) $(PYTHON) -B scripts/ci_check.py

test-plan: ## Show affected checks without running them
	$(BOUNDED_COMMAND) $(PYTHON) -B scripts/test_plan.py

test-affected: ## Execute the affected plan, optionally against TEST_BASE
	$(BOUNDED_COMMAND) $(PYTHON) -B scripts/test_plan.py --run

test-fast: ## Run the fast development tier
	$(BOUNDED_COMMAND) $(PYTHON) -B scripts/test_plan.py --run --fast

test-full: ## Run the full test plan
	$(BOUNDED_COMMAND) $(PYTHON) -B scripts/test_plan.py --run --full

test-inventory: ## List test ownership and coverage
	$(BOUNDED_COMMAND) $(PYTHON) -B scripts/test_inventory.py

test-budget: ## Measure prebuilt tests with TEST_RUNS and TEST_SECONDS
	$(BOUNDED_COMMAND) $(PYTHON) -B scripts/test_budget.py

test-timings: ## Show retained test timings
	$(BOUNDED_COMMAND) $(PYTHON) -B scripts/test_budget.py --timings

test-probe: ## Diagnose the last failed tests
	$(BOUNDED_COMMAND) $(PYTHON) -B scripts/test_budget.py --last-failures

test-ci: ## Execute the serialized CI gates
	$(MAKE) ci

help: ## Show this help
	@rg --no-filename '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk -F':.*?## ' '{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

build: ## Build the whole workspace in debug mode
	$(BOUNDED_COMMAND) $(CARGO) build --workspace --all-targets

release: ## Build the whole workspace with optimizations
	$(BOUNDED_COMMAND) $(CARGO) build --workspace --release

release-cli: ## Build the optional native-assisted CLI bundle in target/cli-bundle
	$(BOUNDED_COMMAND) $(CARGO) build -p fluxen-cli --release --bin mforge --target-dir "$(CLI_MEDIA_TARGET)"
	$(BOUNDED_COMMAND) $(CARGO) build -p fluxen-cli --release --no-default-features --features native-png --bin mforge-png --target-dir "$(CLI_PNG_TARGET)"
	$(BOUNDED_COMMAND) $(PYTHON) scripts/build_cli_bundle.py --media "$(CLI_MEDIA_TARGET)/release/mforge" --native "$(CLI_PNG_TARGET)/release/mforge-png" --destination "$(CLI_BUNDLE)"

run: ## Run the CLI (make run ARGS="input.mp4 -o out.mp4")
	$(BOUNDED_COMMAND) $(CARGO) run -p fluxen-cli -- $(ARGS)

test: ## Run workspace tests; executable examples are verified by examples-quality
	$(PYTHON) scripts/run_with_timeout.py --timeout-seconds $(TEST_TIMEOUT_SECONDS) -- $(CARGO) test --workspace --all-targets --exclude fluxen-examples -- --show-output

test-gpu-required: ## Run wgpu and facade tests with an adapter required
	MOTIONFORGE_REQUIRE_GPU=1 $(PYTHON) scripts/run_with_timeout.py --timeout-seconds $(TEST_TIMEOUT_SECONDS) -- $(PYTHON) -B scripts/test_diagnostics.py --require-complete $(CARGO) test -p fluxen-wgpu -p fluxen --all-targets -- --test-threads=1 --show-output

test-workflow-tools: ## Run bounded workflow helper tests
	$(BOUNDED_COMMAND) $(PYTHON) -B -m unittest discover -s tests/scripts -p 'test_*.py'

bench: ## Run the reproducible wgpu processing benchmark
	$(BOUNDED_COMMAND) $(CARGO) run -p fluxen-benchmarks --release

bench-shuffle: ## Compare GPU Shuffle with OpenCV mixChannels
	WGPU_BACKEND=metal MOTIONFORGE_REQUIRE_GPU=1 $(BOUNDED_COMMAND) $(CARGO) run -p fluxen-benchmarks --release --features opencv-shuffle-bench --bin shuffle_compare

bench-blend-mask-fit: ## Compare GPU alpha matte fit/composite with optimized OpenCV
	WGPU_BACKEND=metal MOTIONFORGE_REQUIRE_GPU=1 $(BOUNDED_COMMAND) $(CARGO) run -p fluxen-benchmarks --release --features opencv-blend-mask-bench --bin blend_mask_fit_compare

bench-graph-parameters: ## Compare static and per-frame graph parameter submission costs
	WGPU_BACKEND=metal MOTIONFORGE_REQUIRE_GPU=1 $(BOUNDED_COMMAND) $(CARGO) run -p fluxen-benchmarks --release --bin graph_parameters

bench-exposure: ## Compare GPU Exposure with OpenCV convertTo
	WGPU_BACKEND=metal MOTIONFORGE_REQUIRE_GPU=1 $(BOUNDED_COMMAND) $(CARGO) run -p fluxen-benchmarks --release --features opencv-exposure-bench --bin exposure_compare

bench-scientific-distance: ## Benchmark scientific Euclidean distance transform scaling
	$(BOUNDED_COMMAND) $(CARGO) run -p fluxen-benchmarks --release --bin scientific_distance_transform

bench-object-marker: ## Benchmark complete GPU Object Marker workloads
	WGPU_BACKEND=metal MOTIONFORGE_REQUIRE_GPU=1 $(BOUNDED_COMMAND) $(CARGO) run -p fluxen-benchmarks --release --bin object_marker_pipeline

bench-object-marker-stages: ## Profile isolated GPU Object Marker component and watershed stages
	WGPU_BACKEND=metal MOTIONFORGE_REQUIRE_GPU=1 $(BOUNDED_COMMAND) $(CARGO) run -p fluxen-benchmarks --release --bin object_marker_stages

bench-panorama-scaling: ## Benchmark GPU panorama scaling by source count
	MOTIONFORGE_REQUIRE_GPU=1 $(BOUNDED_COMMAND) $(CARGO) run -p fluxen-benchmarks --release --bin panorama_scaling

examples-quality: ## Run every example and verify effect-specific pixel behavior
	$(BOUNDED_COMMAND) $(CARGO) build -p fluxen-cli
	@set -e; for example in blur sobel color color-management post-correction custom-shader animated-exposure volume lut temporal-blend blend shuffle motion warp tiles optical-flare glow bloom exr temporal-effects descriptors named-planes aov-exr vfr runtime video-pipeline low-level-graph custom-processor classic-processing morphology object-marker multifocus panorama gpu-storage allocation-plan gpu-watershed scientific-segmentation scientific-dataset scientific-formats scientific-chunked scientific-workflow onnx-segmentation; do \
		MFORGE_BIN=target/debug/mforge $(PYTHON) scripts/run_with_timeout.py --timeout-seconds $(EXAMPLE_TIMEOUT_SECONDS) -- $(CARGO) run -p fluxen-examples --bin $$example; \
		done
	@$(PYTHON) -c 'from pathlib import Path; import shutil; shutil.rmtree(Path("examples/optical_flare/cli-output"), ignore_errors=True); shutil.rmtree(Path("examples/optical_flare/output/cli-flare"), ignore_errors=True)'
	@$(PYTHON) -c 'from pathlib import Path; import shutil; shutil.rmtree(Path("examples/optical_flare/output/animated-cli"), ignore_errors=True)'
	WGPU_BACKEND=metal MOTIONFORGE_REQUIRE_GPU=1 $(PYTHON) scripts/run_with_timeout.py --timeout-seconds $(EXAMPLE_TIMEOUT_SECONDS) -- target/debug/mforge \
		-i base='still:examples/optical_flare/input/frame-001.png' \
		--filter-complex '[base]lens-flare=scene=examples/optical_flare/scene.json[flare]' \
		-map '[flare]' -o 'examples/optical_flare/output/cli-flare/frame-%03d.png'
	WGPU_BACKEND=metal MOTIONFORGE_REQUIRE_GPU=1 $(PYTHON) scripts/run_with_timeout.py --timeout-seconds $(EXAMPLE_TIMEOUT_SECONDS) -- target/debug/mforge \
		-i base='still:examples/optical_flare/input/frame-001.png' \
		--filter-complex '[base]lens-flare=scene=examples/optical_flare/scene.json[flare];[flare]sobel[edges]' \
		-map '[edges]' -o 'examples/optical_flare/cli-output/frame-%03d.png'
	WGPU_BACKEND=metal MOTIONFORGE_REQUIRE_GPU=1 $(PYTHON) scripts/run_with_timeout.py --timeout-seconds $(EXAMPLE_TIMEOUT_SECONDS) -- target/debug/mforge \
		-i base='examples/optical_flare/input/frame-%03d.png' \
		--filter-complex '[base]lens-flare=scene=examples/optical_flare/scene.json[flare]' \
		--animation examples/optical_flare/animation.mfg.anim.json \
		-map '[flare]' -o 'examples/optical_flare/output/animated-cli/frame-%03d.png'
	MFORGE_BIN=target/debug/mforge $(PYTHON) scripts/run_with_timeout.py --timeout-seconds $(EXAMPLE_TIMEOUT_SECONDS) -- $(CARGO) run -p fluxen-examples --bin temporal-graph
	$(PYTHON) scripts/run_with_timeout.py --timeout-seconds $(EXAMPLE_TIMEOUT_SECONDS) -- $(CARGO) run -p fluxen-examples --bin verify-examples

check-external-consumer: ## Run the public README example from a fresh consumer crate
	$(BOUNDED_COMMAND) ./scripts/check-external-consumer.sh

workflow-contract-check: ## Validate a task contract (make workflow-contract-check CONTRACT=.planning/example/general/task.json)
	@test -n "$(CONTRACT)" || (echo "Set CONTRACT=path/to/task-contract.json" >&2; exit 2)
	$(BOUNDED_COMMAND) $(PYTHON) scripts/validate_task_contract.py "$(CONTRACT)"

fmt: ## Format the workspace
	$(BOUNDED_COMMAND) $(CARGO) fmt --all

fmt-check: ## Check formatting without writing changes
	$(BOUNDED_COMMAND) $(CARGO) fmt --all -- --check

lint: ## Run clippy, warnings are errors
	$(BOUNDED_COMMAND) $(CARGO) clippy --workspace --all-targets -- -D warnings

doc: ## Build and open the API documentation
	$(BOUNDED_COMMAND) $(CARGO) doc --workspace --no-deps --open

clean: ## Remove build artifacts
	$(BOUNDED_COMMAND) $(CARGO) clean

ci: ## Run CI gates sequentially so Cargo and GPU work does not contend
	$(MAKE) ci-wiring
	$(MAKE) architecture-check
	$(MAKE) boundary-check
	$(MAKE) fmt-check
	$(MAKE) lint
	$(MAKE) test
	$(MAKE) test-workflow-tools
	$(MAKE) examples-quality
	$(MAKE) check-external-consumer
