.PHONY: check run test

check:
	cargo check -p ollamaclient
	cargo clippy -p ollamaclient --all-targets -- -D warnings
	cargo fmt -p ollamaclient -- --check

run:
	cargo run -p ollamaclient --example example

test:
	cargo test -p ollamaclient
