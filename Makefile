CARGO ?= cargo

.DEFAULT_GOAL := help

.PHONY: help build release run test fmt fmt-check lint doc clean ci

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

ci: fmt-check lint test ## Everything CI runs
