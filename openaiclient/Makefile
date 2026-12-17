.PHONY: check run test

check:
	cargo check -p openaiclient
	cargo clippy -p openaiclient --all-targets -- -D warnings
	cargo fmt -p openaiclient -- --check

run:
	cargo run -p openaiclient --example openaiclient-example

test:
	cargo test -p openaiclient
