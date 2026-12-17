.PHONY: check run test

check:
	cargo check -p categorize
	cargo clippy -p categorize --all-targets -- -D warnings
	cargo fmt -p categorize -- --check

run:
	cargo run -p categorize --example categorize-example

test:
	cargo test -p categorize
