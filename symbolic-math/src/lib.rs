//! # symbolic-math
//!
//! A symbolic mathematics library, ported from Common Lisp `symbolic-math`.
//!
//! Provides data structures and operations for symbolic polynomial algebra,
//! differentiation, and integration.
//!
//! ## Modules
//!
//! - **`expr`** — Core data types: `Variable`, `Constant`, `Term`, `Polynomial`, `Integral`
//! - **`diff`** — Symbolic differentiation (power rule, higher-order derivatives)
//! - **`integ`** — Symbolic integration (reverse power rule, definite integrals)
//!
//! ## Rust Concepts Covered
//!
//! - **Enums with data**: `Constant`, `Bound` for symbolic vs. numeric values
//! - **Operator overloading**: `Add`, `Sub`, `Mul`, `Neg`, `Display` for polynomials
//! - **Immutable value types**: all operations return new structs
//! - **`#[derive]`**: `Clone`, `Debug`, `PartialEq` throughout
//! - **Iterator chains**: `map`, `filter`, `fold` for term manipulation
//! - **`HashMap`**: combining like terms during normalisation
//!
//! ## Example
//!
//! ```rust
//! use symbolic_math::expr::*;
//! use symbolic_math::diff;
//!
//! let x = Variable::new("x");
//! // Build 3x² - x + 5
//! let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
//! println!("p  = {p}");
//!
//! let dp = diff::differentiate(&p);
//! println!("p' = {dp}");            // 6x - 1
//!
//! let ddp = diff::differentiate(&dp);
//! println!("p'' = {ddp}");           // 6
//! ```

pub mod diff;
pub mod expr;
pub mod integ;
