.PHONY: check run test

check:
	cargo check -p probability
	cargo clippy -p probability --all-targets -- -D warnings
	cargo fmt -p probability -- --check

run:
	cargo test -p probability --test demo_tests -- --nocapture

test:
	cargo test -p probability
