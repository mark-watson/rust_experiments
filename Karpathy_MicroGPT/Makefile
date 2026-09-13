.PHONY: check run test

check:
	cargo check -p microgpt
	cargo clippy -p microgpt --all-targets -- -D warnings
	cargo fmt -p microgpt -- --check

run:
	cargo run -p microgpt --release

test:
	cargo test -p microgpt
