.PHONY: check run test

check:
	cargo check -p genetic
	cargo clippy -p genetic --all-targets -- -D warnings
	cargo fmt -p genetic -- --check

run:
	cargo run -p genetic --example genetic-example

test:
	cargo test -p genetic
