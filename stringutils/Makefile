.PHONY: check run test

check:
	cargo check -p stringutils
	cargo clippy -p stringutils --all-targets -- -D warnings
	cargo fmt -p stringutils -- --check

run:
	cargo run -p stringutils --example stringutils-example

test:
	cargo test -p stringutils
