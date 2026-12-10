# Estimating Pi in Rust (with Python bindings)

Estimates the value of π using three different algorithms, written in Rust
with no external crates. The same code is exposed as a shared library so it
can be called from Python via `ctypes`.

## Algorithms

| Algorithm | How it works | Convergence |
|---|---|---|
| **Monte Carlo** | Random points in a unit square; the fraction landing inside the quarter circle (x² + y² ≤ 1) approximates π/4. Uses an inline xorshift RNG. | Slow: error shrinks as O(1/√n) |
| **Leibniz (Gregory) series** | π/4 = 1 − 1/3 + 1/5 − 1/7 + ⋯ | Very slow: error shrinks as O(1/n) |
| **Nilakantha series** | π = 3 + 4/(2·3·4) − 4/(4·5·6) + 4/(6·7·8) − ⋯ | Fast: error shrinks as O(1/n³) |

## Files

- `src/lib.rs`: the three estimators, `#[no_mangle] extern "C"` exports used by Python, and unit tests
- `src/bin/pi.rs`: command line demo that compares the estimators
- `Cargo.toml`: builds the library both as a `cdylib` (`libpilib`, for Python) and an `rlib` (for the binary and tests)
- `test_pi.py`: Python test harness that loads the compiled library with `ctypes`
- `Makefile`: common tasks

This crate is a member of the top level Cargo workspace, so build output goes
to `../target`.

## Make targets

```sh
make run          # run the Rust demo
make build-lib    # build ../target/release/libpilib.{dylib,so}
make test         # Rust unit tests + Python ctypes tests
make test-rust    # Rust unit tests only
make test-python  # build the library, then run test_pi.py
make check        # cargo check, clippy (-D warnings), fmt --check
make clean
```

Example output of `make run`:

```
pi = 3.141592653589793 (true)
Monte Carlo (10^7 samples): 3.141012  error 0.000581
Leibniz (10^6 terms):       3.141592  error 0.000001
Nilakantha (10^6 terms):    3.141592653590  error 6.22e-15
```

Example output of `make test-python`:

```
PASS  monte_carlo (10^6 samples): 3.140384000000  (error 1.209e-03, tol 1e-02)
PASS  leibniz (10^5 terms): 3.141582653590  (error 1.000e-05, tol 1e-04)
PASS  nilakantha (10^4 terms): 3.141592653590  (error 2.549e-13, tol 1e-08)
All tests passed.
```

The exported C functions are:

- `pi_monte_carlo(samples: u64, seed: u64) -> f64`
- `pi_leibniz(terms: u64) -> f64`
- `pi_nilakantha(terms: u64) -> f64`

Set `PILIB_PATH` to load the shared library from a different location.

## Requirements

- Rust toolchain (cargo)
- [uv](https://docs.astral.sh/uv/) for the Python tests (stdlib only, no dependencies)
