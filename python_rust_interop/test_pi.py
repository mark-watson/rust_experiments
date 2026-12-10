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
