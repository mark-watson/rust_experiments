.PHONY: check run test

check:
	cargo check -p mazesearch
	cargo clippy -p mazesearch --all-targets -- -D warnings
	cargo fmt -p mazesearch -- --check

run:
	cargo run -p mazesearch --example mazesearch-example

test:
	cargo test -p mazesearch
