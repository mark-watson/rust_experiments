.PHONY: check run test

check:
	cargo check -p graphsearch
	cargo clippy -p graphsearch --all-targets -- -D warnings
	cargo fmt -p graphsearch -- --check

run:
	cargo run -p graphsearch --example demo

test:
	cargo test -p graphsearch
