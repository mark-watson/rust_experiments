.PHONY: check run test

check:
	cargo check -p symbolic-math
	cargo clippy -p symbolic-math --all-targets -- -D warnings
	cargo fmt -p symbolic-math -- --check

run:
	cargo test -p symbolic-math --test demo_tests -- --nocapture

test:
	cargo test -p symbolic-math
