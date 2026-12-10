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
