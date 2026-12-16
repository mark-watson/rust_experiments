TOPIC ?= Let us plan a 3-day weekend trip together on a $$500 budget.
ROUNDS ?= 2
MODEL ?= accounts/fireworks/models/deepseek-v4p1-flash-1214

.PHONY: help build release test run example example-interactive clean

help:
	@echo "Targets:"
	@echo "  make build                Build the debug binary"
	@echo "  make release              Build the release binary"
	@echo "  make test                 Run unit tests"
	@echo "  make example              Run a non-interactive example (prints table + concise logs)"
	@echo "  make example-interactive  Run the example topic and stay in interactive mode"
	@echo "  make run                  Start in interactive mode (prompts for topic)"
	@echo "  make clean                Remove Cargo build artifacts"
	@echo ""
	@echo "Variables: TOPIC, ROUNDS (default: $(ROUNDS)), MODEL (default: $(MODEL))"

build:
	cargo build

release:
	cargo build --release

test:
	cargo test

run:
	cargo run -- --rounds $(ROUNDS) --model "$(MODEL)"

example:
	cargo run -- --topic '$(TOPIC)' --rounds $(ROUNDS) --model '$(MODEL)' --no-interactive

example-interactive:
	cargo run -- --topic '$(TOPIC)' --rounds $(ROUNDS) --model '$(MODEL)'

clean:
	cargo clean
