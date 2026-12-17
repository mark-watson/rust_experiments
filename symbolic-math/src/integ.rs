//! Symbolic integration of polynomials.
//!
//! Implements the reverse power rule and the fundamental theorem of calculus:
//!
//!   Reverse power rule:  ∫ c · xⁿ dx = (c / (n+1)) · xⁿ⁺¹ + C
//!
//!   Sum rule:            ∫ (p + q) dx = ∫p dx + ∫q dx
//!
//!   Fundamental theorem: `∫[a,b] f(x) dx = F(b) − F(a)`
//!                        where F is the antiderivative of f
//!
//! # Rust Concepts
//!
//! - **Iterator `map`**: applying the reverse power rule to each term
//! - **`Bound` enum**: resolving numeric and symbolic integration bounds

use crate::expr::{Bound, Integral, Polynomial, Term};

// -------------------------------------------------------------------------
// Term-level integration (reverse power rule)
// -------------------------------------------------------------------------

/// Apply the reverse power rule to a single term.
///
/// ∫ c · xⁿ dx = (c / (n+1)) · xⁿ⁺¹
///
/// The constant of integration (+C) is handled at the polynomial level.
///
/// # Example
///
/// ```rust
/// use symbolic_math::expr::{Variable, Term};
/// use symbolic_math::integ::integrate_term;
///
/// let x = Variable::new("x");
/// let t = Term::new(3.0, &x, 2);  // 3x²
/// let it = integrate_term(&t);
/// // ∫3x² dx = x³ (coefficient 3/3 = 1)
/// assert_eq!(format!("{it}"), "x³");
/// ```
pub fn integrate_term(term: &Term) -> Term {
    let new_exp = term
        .exponent
        .checked_add(1)
        .expect("exponent overflow in integration");
    let new_coef = term.coefficient / new_exp as f64;
    Term {
        coefficient: new_coef,
        var_name: term.var_name.clone(),
        exponent: new_exp,
    }
}

// -------------------------------------------------------------------------
// Polynomial antiderivative (sum + reverse power)
// -------------------------------------------------------------------------

/// Return the antiderivative of a polynomial (without the constant of integration).
///
/// Applies the reverse power rule to each term and the sum rule across terms.
///
/// # Example
///
/// ```rust
/// use symbolic_math::expr::*;
/// use symbolic_math::integ::integrate;
///
/// let x = Variable::new("x");
/// let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
/// let ip = integrate(&p);
/// // ∫(3x² - x + 5) dx = x³ - 0.5x² + 5x
/// assert_eq!(format!("{ip}"), "x³ - 0.5x² + 5x");
/// ```
pub fn integrate(poly: &Polynomial) -> Polynomial {
    // `from_terms` already normalises the empty case to the zero polynomial.
    let new_terms: Vec<Term> = poly.terms.iter().map(integrate_term).collect();
    Polynomial::from_terms(&poly.var_name, new_terms)
}

// -------------------------------------------------------------------------
// Definite integral evaluation (Fundamental Theorem of Calculus)
// -------------------------------------------------------------------------

/// Evaluate the definite integral ∫[lower, upper] poly dx numerically.
///
/// Uses the Fundamental Theorem of Calculus: F(b) − F(a).
///
/// # Example
///
/// ```rust
/// use symbolic_math::expr::*;
/// use symbolic_math::integ::evaluate_definite;
///
/// let x = Variable::new("x");
/// let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
/// let result = evaluate_definite(&p, &Bound::Numeric(0.0), &Bound::Numeric(1.0));
/// assert!((result - 5.5).abs() < 1e-10);
/// ```
pub fn evaluate_definite(poly: &Polynomial, lower: &Bound, upper: &Bound) -> f64 {
    let antideriv = integrate(poly);
    let a = lower.numeric_value();
    let b = upper.numeric_value();
    antideriv.evaluate(b) - antideriv.evaluate(a)
}

/// Evaluate a definite `Integral` struct numerically.
///
/// Returns `None` if the integral is indefinite.
pub fn evaluate_integral(integral: &Integral) -> Option<f64> {
    match (&integral.lower, &integral.upper) {
        (Some(lo), Some(hi)) => Some(evaluate_definite(&integral.integrand, lo, hi)),
        _ => None,
    }
}

// -------------------------------------------------------------------------
// Higher-order (iterated) antiderivatives
// -------------------------------------------------------------------------

/// Return the n-th iterated antiderivative of a polynomial.
///
/// - `integrate_n(p, 0)` → p (identity)
/// - `integrate_n(p, 1)` → ∫p dx
/// - `integrate_n(p, 2)` → ∫∫p dx dx
///
/// # Example
///
/// ```rust
/// use symbolic_math::expr::*;
/// use symbolic_math::integ::integrate_n;
///
/// let x = Variable::new("x");
/// let p = Polynomial::new(&x, vec![(6.0, 1), (2.0, 0)]);
/// // ∫(6x + 2) dx = 3x² + 2x
/// // ∫∫(6x + 2) dx dx = x³ + x²
/// let iip = integrate_n(&p, 2);
/// assert_eq!(format!("{iip}"), "x³ + x²");
/// ```
pub fn integrate_n(poly: &Polynomial, n: u32) -> Polynomial {
    if n == 0 {
        poly.clone()
    } else {
        integrate_n(&integrate(poly), n - 1)
    }
}

// -------------------------------------------------------------------------
// Convenience: sym-integral shell constructors
// -------------------------------------------------------------------------

/// Create an indefinite integral wrapping a polynomial.
pub fn make_indefinite_integral(poly: &Polynomial) -> Integral {
    Integral::indefinite(poly.clone())
}

/// Create a definite integral wrapping a polynomial with bounds.
pub fn make_definite_integral(poly: &Polynomial, lower: Bound, upper: Bound) -> Integral {
    Integral::definite(poly.clone(), lower, upper)
}

// -------------------------------------------------------------------------
// Tests
// -------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{Constant, Variable};

    fn make_x() -> Variable {
        Variable::new("x")
    }

    #[test]
    fn test_integrate_term() {
        let x = make_x();
        let t = Term::new(3.0, &x, 2);
        let it = integrate_term(&t);
        assert_eq!(format!("{it}"), "x³");
    }

    #[test]
    fn test_integrate_polynomial() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
        let ip = integrate(&p);
        assert_eq!(format!("{ip}"), "x³ - 0.5x² + 5x");
    }

    #[test]
    fn test_integrate_zero() {
        let x = make_x();
        let zero = Polynomial::zero(&x);
        let iz = integrate(&zero);
        assert!(iz.is_zero());
    }

    #[test]
    fn test_definite_integral_01() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
        let result = evaluate_definite(&p, &Bound::Numeric(0.0), &Bound::Numeric(1.0));
        assert!((result - 5.5).abs() < 1e-10);
    }

    #[test]
    fn test_definite_integral_with_pi() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
        let pi = std::f64::consts::PI;
        let expected = pi.powi(3) - 0.5 * pi.powi(2) + 5.0 * pi;
        let result = evaluate_definite(&p, &Bound::Numeric(0.0), &Bound::Symbolic(Constant::pi()));
        assert!((result - expected).abs() < 1e-10);
    }

    #[test]
    fn test_integrate_n() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(6.0, 1), (2.0, 0)]);
        let iip = integrate_n(&p, 2);
        assert_eq!(format!("{iip}"), "x³ + x²");
    }

    #[test]
    fn test_differentiate_integrate_roundtrip() {
        use crate::diff::differentiate;
        let x = make_x();
        let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
        // d/dx ∫p dx == p (up to the dropped constant of integration,
        // which differentiation removes anyway)
        assert_eq!(differentiate(&integrate(&p)), p);
    }

    #[test]
    fn test_evaluate_integral_struct() {
        let x = make_x();
        let q = Polynomial::new(&x, vec![(6.0, 1), (2.0, 0)]);
        let def = Integral::definite(q, Bound::Numeric(0.0), Bound::Numeric(1.0));
        let result = evaluate_integral(&def).unwrap();
        assert!((result - 5.0).abs() < 1e-10);
    }
}
