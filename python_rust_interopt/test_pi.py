"""Test the Rust pi library (pi.rs built as a cdylib) via ctypes.

Usage: uv run test_pi.py
"""

import ctypes
import math
import sys
from pathlib import Path

LIB_PATH = Path(__file__).parent / "target" / "release" / "libpilib.dylib"

if not LIB_PATH.exists():
    sys.exit(f"Missing {LIB_PATH}. Run: cargo build --release")

lib = ctypes.CDLL(str(LIB_PATH))

lib.pi_monte_carlo.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
lib.pi_monte_carlo.restype = ctypes.c_double
lib.pi_leibniz.argtypes = [ctypes.c_uint64]
lib.pi_leibniz.restype = ctypes.c_double
lib.pi_nilakantha.argtypes = [ctypes.c_uint64]
lib.pi_nilakantha.restype = ctypes.c_double


def check(name: str, estimate: float, tolerance: float) -> None:
    error = abs(estimate - math.pi)
    status = "PASS" if error <= tolerance else "FAIL"
    print(f"{status}  {name}: {estimate:.12f}  (error {error:.3e}, tol {tolerance:.0e})")
    assert error <= tolerance, f"{name} estimate {estimate} too far from pi"


def main() -> None:
    check("monte_carlo (10^6 samples)", lib.pi_monte_carlo(1_000_000, 0xDEADBEEF), 0.01)
    check("leibniz (10^5 terms)", lib.pi_leibniz(100_000), 1e-4)
    check("nilakantha (10^4 terms)", lib.pi_nilakantha(10_000), 1e-8)
    print("All tests passed.")


if __name__ == "__main__":
    main()