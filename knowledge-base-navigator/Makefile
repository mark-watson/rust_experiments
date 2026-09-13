.PHONY: check run test

check:
	cargo check -p knowledge-base-navigator
	cargo clippy -p knowledge-base-navigator --all-targets -- -D warnings
	cargo fmt -p knowledge-base-navigator -- --check

run:
	cargo run -p knowledge-base-navigator

test:
	cargo test -p knowledge-base-navigator
