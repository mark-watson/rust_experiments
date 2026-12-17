.PHONY: check run test

check:
	cargo check -p neural
	cargo clippy -p neural --all-targets -- -D warnings
	cargo fmt -p neural -- --check

run:
	cargo run -p neural --example neural-example

test:
	cargo test -p neural
