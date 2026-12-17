.PHONY: check run test

check:
	cargo check -p entities
	cargo clippy -p entities --all-targets -- -D warnings
	cargo fmt -p entities -- --check

run:
	cargo run -p entities --example entities-example

test:
	cargo test -p entities
