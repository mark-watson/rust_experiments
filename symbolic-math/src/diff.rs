//! Symbolic differentiation of polynomials.
//!
//! Implements the standard polynomial differentiation rules:
//!
//!   Power rule:   d/dx(c · xⁿ)  = n·c · xⁿ⁻¹   (n ≥ 1)
//!                 d/dx(constant) = 0
//!
//!   Sum rule:     d/dx(p + q) = p' + q'
//!                 (handled automatically because polynomials are sums of terms)
//!
//! # Rust Concepts
//!
//! - **`filter_map`**: differentiate each term, dropping zeros
//! - **Recursion**: higher-order derivatives via `differentiate_n`

use crate::expr::{Polynomial, Term};

// -------------------------------------------------------------------------
// Term-level differentiation (power rule)
// -------------------------------------------------------------------------

/// Apply the power rule to a single term.
///
/// d/dx(c · xⁿ) = n·c · xⁿ⁻¹  for n ≥ 1
/// d/dx(c)       = 0             for n = 0  (returns None)
///
/// # Example
///
/// ```rust
/// use symbolic_math::expr::{Variable, Term};
/// use symbolic_math::diff::differentiate_term;
///
/// let x = Variable::new("x");
/// let t = Term::new(3.0, &x, 2);  // 3x²
/// let dt = differentiate_term(&t).unwrap();
/// assert_eq!(format!("{dt}"), "6x");
/// ```
pub fn differentiate_term(term: &Term) -> Option<Term> {
    if term.exponent == 0 {
        None // constant term → zero
    } else {
        Some(Term {
            coefficient: term.coefficient * term.exponent as f64,
            var_name: term.var_name.clone(),
            exponent: term.exponent - 1,
        })
    }
}

// -------------------------------------------------------------------------
// Polynomial differentiation (sum + power)
// -------------------------------------------------------------------------

/// Differentiate a polynomial with respect to its variable.
///
/// Uses the power rule on each term and the sum rule across terms.
///
/// # Example
///
/// ```rust
/// use symbolic_math::expr::*;
/// use symbolic_math::diff::differentiate;
///
/// let x = Variable::new("x");
/// let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
/// let dp = differentiate(&p);
/// assert_eq!(format!("{dp}"), "6x - 1");
/// ```
pub fn differentiate(poly: &Polynomial) -> Polynomial {
    let new_terms: Vec<Term> = poly
        .terms
        .iter()
        .filter_map(|t| differentiate_term(t))
        .collect();

    if new_terms.is_empty() {
        Polynomial {
            var_name: poly.var_name.clone(),
            terms: Vec::new(),
        }
    } else {
        Polynomial::from_terms(&poly.var_name, new_terms)
    }
}

// -------------------------------------------------------------------------
// Higher-order derivatives
// -------------------------------------------------------------------------

/// Compute the n-th derivative of a polynomial.
///
/// - `differentiate_n(p, 0)` → p (identity)
/// - `differentiate_n(p, 1)` → p'
/// - `differentiate_n(p, 2)` → p''
///
/// # Example
///
/// ```rust
/// use symbolic_math::expr::*;
/// use symbolic_math::diff::differentiate_n;
///
/// let x = Variable::new("x");
/// let p = Polynomial::new(&x, vec![(1.0, 4), (-2.0, 3), (1.0, 1)]);
/// let d2 = differentiate_n(&p, 2);
/// assert_eq!(format!("{d2}"), "12x² - 12x");
/// ```
pub fn differentiate_n(poly: &Polynomial, n: u32) -> Polynomial {
    if n == 0 {
        poly.clone()
    } else {
        differentiate_n(&differentiate(poly), n - 1)
    }
}

// -------------------------------------------------------------------------
// Convenience: numerical gradient & critical-point test
// -------------------------------------------------------------------------

/// Evaluate the derivative of `poly` at `value`.
///
/// Differentiates symbolically, then evaluates numerically.
///
/// # Example
///
/// ```rust
/// use symbolic_math::expr::*;
/// use symbolic_math::diff::gradient_at;
///
/// let x = Variable::new("x");
/// let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
/// assert_eq!(gradient_at(&p, 0.0), -1.0);
/// assert_eq!(gradient_at(&p, 1.0), 5.0);
/// ```
pub fn gradient_at(poly: &Polynomial, value: f64) -> f64 {
    differentiate(poly).evaluate(value)
}

/// Return `true` if `value` is (numerically) a critical point of `poly`,
/// i.e. |p'(value)| < `tolerance`.
///
/// # Example
///
/// ```rust
/// use symbolic_math::expr::*;
/// use symbolic_math::diff::critical_point_p;
///
/// let x = Variable::new("x");
/// let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
/// // p' = 6x - 1 = 0  →  x = 1/6
/// assert!(critical_point_p(&p, 1.0 / 6.0, 1e-9));
/// assert!(!critical_point_p(&p, 0.0, 1e-9));
/// ```
pub fn critical_point_p(poly: &Polynomial, value: f64, tolerance: f64) -> bool {
    gradient_at(poly, value).abs() < tolerance
}

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::Variable;

    fn make_x() -> Variable {
        Variable::new("x")
    }

    #[test]
    fn test_differentiate_constant() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(5.0, 0)]);
        let dp = differentiate(&p);
        assert!(dp.is_zero());
    }

    #[test]
    fn test_differentiate_linear() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(3.0, 1), (7.0, 0)]);
        let dp = differentiate(&p);
        assert_eq!(format!("{dp}"), "3");
    }

    #[test]
    fn test_differentiate_quadratic() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
        let dp = differentiate(&p);
        assert_eq!(format!("{dp}"), "6x - 1");
    }

    #[test]
    fn test_differentiate_higher_order() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
        let ddp = differentiate_n(&p, 2);
        assert_eq!(format!("{ddp}"), "6");

        let dddp = differentiate_n(&p, 3);
        assert!(dddp.is_zero());
    }

    #[test]
    fn test_gradient_at() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
        assert_eq!(gradient_at(&p, 0.0), -1.0);
        assert_eq!(gradient_at(&p, 1.0), 5.0);
    }

    #[test]
    fn test_critical_point() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
        assert!(critical_point_p(&p, 1.0 / 6.0, 1e-9));
        assert!(!critical_point_p(&p, 0.0, 1e-9));
    }
}
