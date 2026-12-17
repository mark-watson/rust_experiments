.PHONY: check run test

check:
	cargo check -p fasttag
	cargo clippy -p fasttag --all-targets -- -D warnings
	cargo fmt -p fasttag -- --check

run:
	cargo run -p fasttag --example fasttag-example

test:
	cargo test -p fasttag
