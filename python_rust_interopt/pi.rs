// Run this file with: cargo run --bin pi
// Build the shared library for Python (ctypes) with: cargo build --release
#![allow(dead_code)] // `main` is unused when this file is compiled as the lib

use std::f64::consts;

/// Monte Carlo method: drop random points in a unit square and count
/// the fraction that land inside the quarter circle of radius 1.
fn monte_carlo(samples: u64, rng_seed: u64) -> f64 {
    // Simple xorshift RNG to avoid pulling in the `rand` crate.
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
fn leibniz(terms: u64) -> f64 {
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
fn nilakantha(terms: u64) -> f64 {
    let mut sum = 3.0;
    for k in 0..terms {
        let n = 2.0 * k as f64 + 2.0; // 2, 4, 6, ...
        let term = 4.0 / (n * (n + 1.0) * (n + 2.0));
        sum += if k % 2 == 0 { term } else { -term };
    }
    sum
}

// C ABI exports used by test_pi.py via ctypes.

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

fn main() {
    let mc = monte_carlo(10_000_000, 0x5eed_cafe_u64);
    let lev = leibniz(1_000_000);
    let nil = nilakantha(1_000_000);

    println!("pi = {:.15} (true)", consts::PI);
    println!("Monte Carlo (10^7 samples): {:.6}  error {:.6}", mc, (mc - consts::PI).abs());
    println!("Leibniz (10^6 terms):       {:.6}  error {:.6}", lev, (lev - consts::PI).abs());
    println!("Nilakantha (10^6 terms):    {:.12}  error {:.2e}", nil, (nil - consts::PI).abs());
}