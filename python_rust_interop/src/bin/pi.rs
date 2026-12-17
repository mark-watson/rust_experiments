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
