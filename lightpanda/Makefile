.PHONY: check run test

check:
	cargo check -p lightpanda
	cargo clippy -p lightpanda --all-targets -- -D warnings
	cargo fmt -p lightpanda -- --check

run:
	cargo run -p lightpanda --example lightpanda-example

test:
	cargo test -p lightpanda
