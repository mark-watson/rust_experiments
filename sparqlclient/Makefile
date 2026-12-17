.PHONY: check run test

check:
	cargo check -p sparqlclient
	cargo clippy -p sparqlclient --all-targets -- -D warnings
	cargo fmt -p sparqlclient -- --check

run:
	cargo run -p sparqlclient --example sparqlclient-example

test:
	cargo test -p sparqlclient
