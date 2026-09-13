.PHONY: check run test

check:
	cargo check -p webkit-rust
	cargo clippy -p webkit-rust --all-targets -- -D warnings
	cargo fmt -p webkit-rust -- --check

run:
	cargo run -p webkit-rust --example hello_world

test:
	cargo test -p webkit-rust
