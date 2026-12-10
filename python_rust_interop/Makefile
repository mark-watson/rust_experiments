.PHONY: check run build-lib test test-rust test-python clean

PKG := python_rust_interop

check:
	cargo check -p $(PKG)
	cargo clippy -p $(PKG) --all-targets -- -D warnings
	cargo fmt -p $(PKG) -- --check

# Run the Rust command line demo
run:
	cargo run -p $(PKG) --bin pi --release

# Build the shared library (cdylib) that Python loads with ctypes
build-lib:
	cargo build -p $(PKG) --lib --release

test: test-rust test-python

test-rust:
	cargo test -p $(PKG)

test-python: build-lib
	uv run test_pi.py

clean:
	cargo clean -p $(PKG)
