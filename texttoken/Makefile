.PHONY: check run test

check:
	cargo check -p texttoken
	cargo clippy -p texttoken --all-targets -- -D warnings
	cargo fmt -p texttoken -- --check

run:
	cargo run -p texttoken --example texttoken-example

test:
	cargo test -p texttoken
