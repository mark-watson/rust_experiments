# Calling Rust from Python

Python is the dominant language for data science and AI work. It has an enormous ecosystem, a friendly REPL, and notebooks that make exploration easy. Its weakness is raw speed: a tight numeric loop written in pure Python runs tens to hundreds of times slower than the same loop compiled to machine code. The usual answer has always been to write the hot inner loop in a compiled language and call it from Python. NumPy, PyTorch, pandas, and most of the scientific Python stack follow exactly this pattern, with the compiled part written in C, C++, or Fortran.

Rust is an excellent choice for that compiled part. It produces machine code as fast as C, but the compiler rules out whole categories of memory bugs that make C extensions fragile. Increasingly, popular Python tools such as the Polars data frame library, the `uv` and `ruff` developer tools, and the Hugging Face `tokenizers` package are Rust programs wearing a Python interface.

The bridge between the two languages is the **C Application Binary Interface (ABI)**. An ABI is a low level contract that says how function arguments are passed (in which registers or stack slots), how values are returned, and how symbol names appear in a compiled library. Nearly every language can speak the C ABI, so it serves as a common meeting point. Rust can export functions that follow it, and Python's standard library module `ctypes` can load any shared library and call functions that follow it. No third party packages are needed on either side.

In this chapter we write a small Rust library that estimates the value of `\pi`$ using three classic algorithms, build it as a shared library, and call it from a Python test script. The algorithms are simple enough that the interesting part is the interop itself, yet different enough in their convergence behavior that the results are worth discussing.

The source code for this chapter is in the **python_rust_interop** crate.


## Three Ways to Estimate Pi

Before looking at any code, let us review the mathematics behind the three estimators. Each one trades simplicity for speed of convergence in a different way.

### Monte Carlo Sampling

Imagine a unit square with corners at `(0,0)`$ and `(1,1)`$, and a quarter circle of radius 1 centered at the origin drawn inside it. The area of the square is 1 and the area of the quarter circle is `\pi/4`$. If we drop points uniformly at random in the square, the fraction that land inside the quarter circle (those with `x^2 + y^2 \le 1`$) approaches `\pi/4`$. Multiplying that fraction by 4 gives an estimate of `\pi`$.

Monte Carlo methods are a general family of algorithms that answer deterministic questions with random sampling. They are easy to write and they generalize to high dimensional integrals where other methods fail, but they converge slowly. Each sample is a Bernoulli trial with success probability `p = \pi/4`$, so the standard deviation of the estimate after `n`$ samples is:

```$
\sigma = 4\sqrt{\frac{p(1-p)}{n}} \approx \frac{1.64}{\sqrt{n}}
```

To gain one more correct decimal digit we need one hundred times as many samples.

### The Leibniz Series

In the 17th century Gottfried Leibniz (and, earlier, the Kerala school mathematician Madhava and the Scottish mathematician James Gregory) found that the arctangent of 1 can be written as an infinite alternating series:

```$
\frac{\pi}{4} = 1 - \frac{1}{3} + \frac{1}{5} - \frac{1}{7} + \cdots = \sum_{k=0}^{\infty} \frac{(-1)^k}{2k+1}
```

The series is beautiful but painfully slow. For an alternating series the error after `n`$ terms is bounded by the size of the next term, which gives an error in the estimate of `\pi`$ of roughly `1/n`$. One more correct digit costs ten times as many terms.

### The Nilakantha Series

The 15th century Indian mathematician Nilakantha Somayaji published a series that starts at 3 and adds corrections built from products of three consecutive even and odd integers:

```$
\pi = 3 + \frac{4}{2 \cdot 3 \cdot 4} - \frac{4}{4 \cdot 5 \cdot 6} + \frac{4}{6 \cdot 7 \cdot 8} - \cdots
```

The `k`$-th term has a denominator that grows like `k^3`$, so the error after `n`$ terms shrinks roughly as `1/n^3`$. Ten times as many terms buys about three more correct digits. As we will see, this series reaches the limit of 64 bit floating point precision long before the other two methods get close.


## Project Layout and Crate Configuration

The crate contains four files plus a Makefile:

```text
python_rust_interop/
  Cargo.toml
  Makefile
  src/
    lib.rs      # estimators, C ABI exports, unit tests
    bin/
      pi.rs     # command line demo
  test_pi.py    # Python ctypes test harness
```

The key decision is in `Cargo.toml`. A Rust library is normally compiled as an `rlib`, a Rust specific format that other Rust code can link against but that Python cannot load. To produce a library that Python can open with `ctypes`, we ask Cargo for a `cdylib`, a "C dynamic library." We list both crate types so the same source file serves Python (through the `cdylib`) and Rust (the demo binary and unit tests link against the `rlib`):

```toml
[package]
name = "python_rust_interop"
version = "0.1.0"
edition = "2021"

# The library is built two ways:
#   cdylib -> libpilib.{dylib,so} / pilib.dll, loaded from Python with ctypes
#   rlib   -> a normal Rust library, used by the `pi` binary and unit tests
[lib]
name = "pilib"
path = "src/lib.rs"
crate-type = ["cdylib", "rlib"]

[[bin]]
name = "pi"
path = "src/bin/pi.rs"
```

The `[lib] name` setting controls the file name of the compiled library. Cargo adds the platform's prefix and suffix, so the output is `libpilib.dylib` on macOS, `libpilib.so` on Linux, and `pilib.dll` on Windows. Notice that the crate uses no external dependencies at all; even the random number generator is written inline.


## The Rust Library

Here is the complete listing of `src/lib.rs`. It has three sections: the pure Rust estimator functions, the thin C ABI wrappers that Python calls, and a module of unit tests.

```rust
//! Three ways to estimate pi, written in plain Rust with no external crates.
//!
//! The functions are usable from Rust as an ordinary library and are also
//! exported with the C ABI (`pi_monte_carlo`, `pi_leibniz`, `pi_nilakantha`)
//! so that Python can call them through `ctypes` (see `test_pi.py`).

/// Monte Carlo method: drop random points in a unit square and count
/// the fraction that land inside the quarter circle of radius 1.
/// That fraction approximates pi/4.
pub fn monte_carlo(samples: u64, rng_seed: u64) -> f64 {
    if samples == 0 {
        return 0.0;
    }
    // Simple xorshift RNG to avoid pulling in the `rand` crate.
    // The state must never be zero, so force the low bit on.
    let mut state = rng_seed | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state as f64) / (u64::MAX as f64)
    };

    let mut inside = 0u64;
    for _ in 0..samples {
        let x = next();
        let y = next();
        if x * x + y * y <= 1.0 {
            inside += 1;
        }
    }
    4.0 * inside as f64 / samples as f64
}

/// Leibniz (Gregory) series: pi/4 = 1 - 1/3 + 1/5 - 1/7 + ...
/// Correct, but converges very slowly.
pub fn leibniz(terms: u64) -> f64 {
    (0..terms)
        .map(|k| {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            sign / (2.0 * k as f64 + 1.0)
        })
        .sum::<f64>()
        * 4.0
}

/// Nilakantha series: pi = 3 + 4/(2*3*4) - 4/(4*5*6) + 4/(6*7*8) - ...
/// Converges much faster than Leibniz.
pub fn nilakantha(terms: u64) -> f64 {
    let mut sum = 3.0;
    for k in 0..terms {
        let n = 2.0 * k as f64 + 2.0; // 2, 4, 6, ...
        let term = 4.0 / (n * (n + 1.0) * (n + 2.0));
        sum += if k % 2 == 0 { term } else { -term };
    }
    sum
}

// ---------------------------------------------------------------------------
// C ABI exports, called from Python via ctypes.
// `#[no_mangle]` keeps the symbol names exactly as written and
// `extern "C"` uses the platform C calling convention.
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn pi_monte_carlo(samples: u64, seed: u64) -> f64 {
    monte_carlo(samples, seed)
}

#[no_mangle]
pub extern "C" fn pi_leibniz(terms: u64) -> f64 {
    leibniz(terms)
}

#[no_mangle]
pub extern "C" fn pi_nilakantha(terms: u64) -> f64 {
    nilakantha(terms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn monte_carlo_is_close() {
        assert!((monte_carlo(1_000_000, 42) - PI).abs() < 0.01);
    }

    #[test]
    fn monte_carlo_is_deterministic_for_a_seed() {
        assert_eq!(monte_carlo(10_000, 7), monte_carlo(10_000, 7));
    }

    #[test]
    fn monte_carlo_zero_samples() {
        assert_eq!(monte_carlo(0, 1), 0.0);
    }

    #[test]
    fn leibniz_is_close() {
        assert!((leibniz(100_000) - PI).abs() < 1e-4);
    }

    #[test]
    fn nilakantha_is_close() {
        assert!((nilakantha(10_000) - PI).abs() < 1e-8);
    }

    #[test]
    fn c_exports_match_rust_functions() {
        assert_eq!(pi_leibniz(1000), leibniz(1000));
        assert_eq!(pi_nilakantha(1000), nilakantha(1000));
        assert_eq!(pi_monte_carlo(1000, 3), monte_carlo(1000, 3));
    }
}
```

### The Estimators

The function `monte_carlo` needs random numbers. Rather than depend on the `rand` crate, it implements a **xorshift** generator, a classic algorithm by George Marsaglia that scrambles a 64 bit state with three shift and XOR operations. Xorshift is not suitable for cryptography, but it is fast and statistically good enough for a simulation like this. The generator lives in a closure named `next` that captures `state` mutably, a neat Rust idiom for packaging a small piece of private mutable state without defining a struct. Dividing the 64 bit state by `u64::MAX` maps it to a floating point value in `[0, 1]`$. A xorshift generator that reaches a state of zero stays at zero forever, so `rng_seed | 1` sets the lowest bit to guarantee a nonzero starting state. The early return for `samples == 0` avoids a division by zero that would otherwise produce `NaN`.

Because the generator is seeded explicitly, `monte_carlo` is deterministic: the same seed and sample count always produce the same estimate. This makes the function testable, and the unit test `monte_carlo_is_deterministic_for_a_seed` checks this property.

The function `leibniz` is written in a functional style. It maps each term index `k` to the signed term `\pm 1/(2k+1)`$, sums the resulting iterator with `sum::<f64>()`, and multiplies by 4. The turbofish annotation `::<f64>` tells the compiler which numeric type to accumulate into, since `sum` is generic over its output type. The Rust compiler turns this iterator chain into a loop as efficient as a hand written one.

The function `nilakantha` uses an explicit loop instead. The variable `n` steps through 2, 4, 6, and so on, and each term is `4/(n(n+1)(n+2))`$ with alternating sign. Either style would work for both series; the file shows both so you can compare them.

### The C ABI Exports

The three functions marked `pub extern "C"` are the entire interface between Rust and Python. Two attributes do the work:

- `extern "C"` tells the compiler to use the platform's C calling convention for this function, so that any caller that speaks C (including `ctypes`) knows where to place the arguments and where to find the return value.
- `#[no_mangle]` turns off Rust's **name mangling**. Normally the compiler encodes the module path and a hash into each symbol name so that functions with the same name in different modules do not collide. That is great inside Rust but useless to Python, which needs to look the function up by a plain, predictable string such as `pi_leibniz`.

Notice that the wrappers use only types that have a direct C equivalent: `u64` corresponds to C's `uint64_t` and `f64` corresponds to `double`. Keeping the boundary limited to plain numbers is the simplest and safest way to do FFI (foreign function interface) work. Passing strings, arrays, or structs across the boundary is possible but requires careful attention to memory ownership, since Python and Rust each have their own allocator and their own ideas about who frees what.

Keeping the C wrappers separate from the real implementations is a deliberate design choice. The Rust functions `monte_carlo`, `leibniz`, and `nilakantha` stay idiomatic and are reusable from other Rust code, while the FFI layer is a thin shell that could be swapped for a different binding technology later without touching the algorithms.

### Unit Tests

The `#[cfg(test)]` module is compiled only when running `cargo test`. Each estimator is checked against the constant `std::f64::consts::PI` with a tolerance chosen to match its convergence rate. The final test, `c_exports_match_rust_functions`, verifies that the exported C functions return exactly the same values as the Rust functions they wrap. Since Rust code can call an `extern "C"` function directly, this test catches mistakes in the wrapper layer (for example, swapping the `samples` and `seed` arguments) without needing Python at all.


## The Command Line Demo

The binary in `src/bin/pi.rs` is a small Rust program that uses the library like any other crate. Because the library is named `pilib` in `Cargo.toml`, the binary imports from `pilib`:

```rust
//! Command line demo: compare the three pi estimators.
//! Run with: cargo run -p python_rust_interop --bin pi --release

use pilib::{leibniz, monte_carlo, nilakantha};
use std::f64::consts::PI;

fn main() {
    let mc = monte_carlo(10_000_000, 0x5eed_cafe_u64);
    let lev = leibniz(1_000_000);
    let nil = nilakantha(1_000_000);

    println!("pi = {:.15} (true)", PI);
    println!(
        "Monte Carlo (10^7 samples): {:.6}  error {:.6}",
        mc,
        (mc - PI).abs()
    );
    println!(
        "Leibniz (10^6 terms):       {:.6}  error {:.6}",
        lev,
        (lev - PI).abs()
    );
    println!(
        "Nilakantha (10^6 terms):    {:.12}  error {:.2e}",
        nil,
        (nil - PI).abs()
    );
}
```

The seed `0x5eed_cafe_u64` shows two small Rust conveniences: underscores can be placed anywhere in a numeric literal to improve readability, and a type suffix such as `_u64` fixes the literal's type. The format specifier `{:.2e}` prints a number in scientific notation with two digits after the decimal point, which is the natural way to display very small errors.


## The Python Side: Loading the Library with ctypes

Now for the other half of the bridge. The script `test_pi.py` uses only the Python standard library. It finds the compiled shared library, loads it, declares the signatures of the three exported functions, and checks that each estimate is close enough to `math.pi`:

```python
"""Test the Rust pi library (src/lib.rs built as a cdylib) via ctypes.

Usage:
    make test-python        (builds the library first)
    uv run test_pi.py       (library must already be built)

Set PILIB_PATH to point at a specific shared library file.
"""

import ctypes
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def lib_filename() -> str:
    """Shared library file name for the current platform."""
    if sys.platform == "darwin":
        return "libpilib.dylib"
    if sys.platform == "win32":
        return "pilib.dll"
    return "libpilib.so"


def find_library() -> Path:
    """Locate the compiled library.

    This crate is a member of the parent Cargo workspace, so the build
    output normally lands in ../target/release. A standalone build puts
    it in ./target/release instead.
    """
    if "PILIB_PATH" in os.environ:
        return Path(os.environ["PILIB_PATH"])
    name = lib_filename()
    candidates = [
        HERE.parent / "target" / "release" / name,
        HERE / "target" / "release" / name,
    ]
    for path in candidates:
        if path.exists():
            return path
    sys.exit(f"Could not find {name}. Run: make build-lib")


lib = ctypes.CDLL(str(find_library()))

# Declare the C signatures. Without these, ctypes assumes every argument
# and return value is a C int, which silently corrupts 64-bit and float values.
lib.pi_monte_carlo.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
lib.pi_monte_carlo.restype = ctypes.c_double
lib.pi_leibniz.argtypes = [ctypes.c_uint64]
lib.pi_leibniz.restype = ctypes.c_double
lib.pi_nilakantha.argtypes = [ctypes.c_uint64]
lib.pi_nilakantha.restype = ctypes.c_double


def check(name: str, estimate: float, tolerance: float) -> bool:
    error = abs(estimate - math.pi)
    ok = error <= tolerance
    status = "PASS" if ok else "FAIL"
    print(f"{status}  {name}: {estimate:.12f}  (error {error:.3e}, tol {tolerance:.0e})")
    return ok


def main() -> None:
    results = [
        check("monte_carlo (10^6 samples)", lib.pi_monte_carlo(1_000_000, 0xDEADBEEF), 0.01),
        check("leibniz (10^5 terms)", lib.pi_leibniz(100_000), 1e-4),
        check("nilakantha (10^4 terms)", lib.pi_nilakantha(10_000), 1e-8),
    ]
    if not all(results):
        sys.exit("Some tests failed.")
    print("All tests passed.")


if __name__ == "__main__":
    main()
```

The function `find_library` handles two practical details. First, shared library file names differ across operating systems, so `lib_filename` picks the right one from `sys.platform`. Second, this crate is a member of the book's top level Cargo workspace, and in a workspace every crate's build output goes into the shared `target` directory at the workspace root. The script therefore looks in `../target/release` first and falls back to a local `target/release` for a standalone build. An environment variable `PILIB_PATH` overrides both, which is handy when packaging the library somewhere else.

`ctypes.CDLL` opens the library with the operating system's dynamic loader (`dlopen` on macOS and Linux, `LoadLibrary` on Windows). After that, every exported symbol is available as an attribute of the `lib` object, so `lib.pi_leibniz` refers to the Rust function of the same name. This is exactly why `#[no_mangle]` was necessary on the Rust side.

The most important lines in the script are the `argtypes` and `restype` declarations. A shared library contains symbol names but no type information, so `ctypes` has no way to discover that `pi_leibniz` takes a 64 bit unsigned integer and returns a double. If the declarations are left out, `ctypes` assumes every argument and the return value is a C `int`. The program would still run, but the return value would be read from the wrong register and you would get garbage numbers with no error message. Declaring the signatures is the Python mirror image of the `extern "C"` declarations in Rust: both sides must agree on the contract.

The `check` function compares each estimate to `math.pi` and prints a status line. Note that Python integers such as `0xDEADBEEF` and `1_000_000` are converted automatically to `c_uint64` because of the `argtypes` declaration, and the returned `c_double` comes back as an ordinary Python `float`.


## Building and Running

The crate's Makefile collects the common tasks:

```makefile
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
```

The Python test target depends on `build-lib`, so the shared library is always rebuilt before Python tries to load it. We build in release mode because the estimators loop millions of times and the optimized build is dramatically faster. The script is run with `uv run`, which picks a suitable Python interpreter automatically; since the script uses only the standard library, plain `python3 test_pi.py` works just as well.

Run the Rust demo first:

```text
$ make run
cargo run -p python_rust_interop --bin pi --release
     Running `target/release/pi`
pi = 3.141592653589793 (true)
Monte Carlo (10^7 samples): 3.141012  error 0.000581
Leibniz (10^6 terms):       3.141592  error 0.000001
Nilakantha (10^6 terms):    3.141592653590  error 6.22e-15
```

Then run both test suites:

```text
$ make test
cargo test -p python_rust_interop
...
running 6 tests
test tests::c_exports_match_rust_functions ... ok
test tests::monte_carlo_zero_samples ... ok
test tests::monte_carlo_is_deterministic_for_a_seed ... ok
test tests::nilakantha_is_close ... ok
test tests::leibniz_is_close ... ok
test tests::monte_carlo_is_close ... ok

test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
...
cargo build -p python_rust_interop --lib --release
    Finished `release` profile [optimized] target(s) in 0.12s
uv run test_pi.py
PASS  monte_carlo (10^6 samples): 3.140384000000  (error 1.209e-03, tol 1e-02)
PASS  leibniz (10^5 terms): 3.141582653590  (error 1.000e-05, tol 1e-04)
PASS  nilakantha (10^4 terms): 3.141592653590  (error 2.549e-13, tol 1e-08)
All tests passed.
```

The last four lines were printed by Python, but every number in them was computed by Rust.


## Interpreting the Results

The output lines up closely with the theory from the beginning of the chapter.

**Monte Carlo.** With `10^6`$ samples the predicted standard deviation is about `1.64/\sqrt{10^6} \approx 0.0016`$, and the observed error is 0.0012. With `10^7`$ samples the prediction is about 0.00052 and the observed error is 0.00058. Both observations are within one standard deviation of zero, which is exactly what we expect from a random estimate. Ten times as many samples improved the error only by a factor of about two, a direct illustration of the `1/\sqrt{n}`$ convergence rate. This is why Monte Carlo is rarely used when a closed form series exists, and why it remains popular for high dimensional problems where no such series is available.

**Leibniz.** With `10^5`$ terms the error is `1.000 \times 10^{-5}`$, and the estimate 3.141582653590 differs from `\pi`$ by almost exactly `1/n`$. In fact the digits after the error agree with `\pi`$ perfectly: the partial sums of the Leibniz series are wrong in a very regular way, which is why series acceleration techniques work so well on it. With `10^6`$ terms the error falls to `10^{-6}`$. One digit per factor of ten is slow, but the result is entirely deterministic.

**Nilakantha.** With only `10^4`$ terms the error is `2.5 \times 10^{-13}`$, eight orders of magnitude better than Leibniz with ten times as many terms. The truncation error after `n`$ terms is about half the size of the next term, roughly `4/(2 \cdot (2n)^3)`$, which for `n = 10^4`$ gives `2.5 \times 10^{-13}`$, matching the output. With `10^6`$ terms the theoretical truncation error would be around `10^{-19}`$, but the observed error is `6.2 \times 10^{-15}`$. We have hit the floor of 64 bit floating point arithmetic: an `f64` carries about 16 significant decimal digits, and the rounding errors from a million additions accumulate to a few units in the last place. Beyond this point, adding more terms cannot help without switching to higher precision arithmetic.

**The interop.** The Python results are bit for bit what the Rust unit tests compute, because they run the same compiled machine code. Crossing the language boundary added no numerical error and essentially no overhead: a `ctypes` call costs on the order of a microsecond, while each estimator call does millions of floating point operations. This illustrates the golden rule of Python extensions: make each call across the boundary do a large amount of work. Calling a Rust function once per sample from a Python loop would throw away most of the speed advantage.


## Beyond ctypes: PyO3 and maturin

The `ctypes` approach in this chapter has the virtue of zero dependencies and complete transparency: you can see exactly how data crosses the boundary. For larger projects, the Rust community has built a richer toolchain. The **PyO3** crate lets you write Rust functions annotated with `#[pyfunction]` that accept and return real Python objects (strings, lists, dictionaries, NumPy arrays), raise Python exceptions, and manage the Python Global Interpreter Lock. The **maturin** build tool compiles a PyO3 crate into a standard Python wheel that can be installed with `pip` or `uv` and published to PyPI. Polars, `tokenizers`, and `pydantic-core` are all built this way.

The concepts you learned here carry over directly. PyO3 still produces a `cdylib`, still exports C ABI symbols (the module initialization function that Python looks for on import), and still requires both languages to agree on how values are represented. PyO3 simply generates the conversion code that we wrote by hand with `argtypes` and `restype`.


## Wrap Up

In this chapter we bridged two languages using the lowest common denominator of systems programming, the C ABI. On the Rust side, a `cdylib` crate type, `extern "C"`, and `#[no_mangle]` were enough to export ordinary Rust functions as a shared library. On the Python side, the standard library `ctypes` module loaded that library, and explicit `argtypes` and `restype` declarations completed the contract. Building the library as both a `cdylib` and an `rlib` let us test the same code from Rust and from Python, and keeping the FFI wrappers thin kept the algorithms idiomatic and reusable.

Along the way we compared three estimators for `\pi`$ and saw their theoretical convergence rates show up in real output: `1/\sqrt{n}`$ for Monte Carlo sampling, `1/n`$ for the Leibniz series, and `1/n^3`$ for the Nilakantha series, until the limits of 64 bit floating point arithmetic took over. The general lesson applies far beyond computing `\pi`$: write the heavy numerical inner loop in Rust, keep the interface narrow and coarse grained, and let Python handle orchestration, exploration, and presentation.


## Practice Problems

1. **Timing the boundary.** Write a Python script that uses `time.perf_counter` to time `lib.pi_leibniz(10_000_000)` and compare it to a pure Python implementation of the same series. Then time one million calls of `lib.pi_leibniz(1)` from a Python loop. What do the two experiments tell you about where the cost of a `ctypes` call goes?

2. **Faster convergence.** Add a fourth estimator using Machin's formula, `\pi/4 = 4\arctan(1/5) - \arctan(1/239)`$, computing each arctangent with its Taylor series `\arctan(x) = x - x^3/3 + x^5/5 - \cdots`$. Export it as `pi_machin(terms: u64) -> f64`, add a Rust unit test, and add a check to `test_pi.py`. How many terms are needed to reach the floating point limit?

3. **Returning an array.** Add an exported function `pi_leibniz_partial_sums(terms: u64, out: *mut f64)` that writes every partial sum into a buffer allocated by Python. On the Python side, create the buffer with `(ctypes.c_double * n)()` and pass it in. Plot the error against the number of terms on a log scale with matplotlib and confirm the `1/n`$ slope. Think carefully about who owns the memory and why the Rust function must be marked `unsafe` internally to write through the raw pointer.

4. **Kahan summation.** The Nilakantha result stalls at an error of about `6 \times 10^{-15}`$ because of accumulated rounding. Implement compensated (Kahan) summation in a variant `nilakantha_kahan` and measure whether the final error improves for `10^6`$ terms.

5. **Parallel Monte Carlo.** Use `std::thread::scope` to split the Monte Carlo sampling across several threads, each with its own xorshift state derived from the seed. Export it as `pi_monte_carlo_parallel(samples: u64, seed: u64, threads: u32) -> f64` and measure the speedup from Python. Why is it important that each thread has an independent seed?

6. **Port to PyO3.** Create a new crate that exposes the same three functions with PyO3's `#[pyfunction]` and `#[pymodule]` attributes, build it with `maturin develop`, and rewrite `test_pi.py` to use `import pilib` instead of `ctypes`. Compare the amount of glue code on each side with the version in this chapter.
