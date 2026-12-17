//! Core data structures for symbolic mathematics.
//!
//! Provides:
//! - `Variable` — a symbolic variable (e.g. x, y, t)
//! - `Constant` — a named constant (e.g. π, e, 9.80665)
//! - `Term` — a monomial: coefficient × variable ^ exponent
//! - `Polynomial` — a polynomial in one variable (ordered terms)
//! - `Integral` — a definite or indefinite integral
//!
//! # Rust Concepts
//!
//! - **`#[derive]` traits**: `Clone`, `Debug`, `PartialEq` for value semantics
//! - **`Display` trait**: human-readable mathematical notation
//! - **Operator overloading**: `Add`, `Sub`, `Neg`, `Mul<f64>` for polynomials
//! - **`HashMap`**: combining like terms during normalisation
//! - **Immutability**: all operations return new structs

use std::collections::HashMap;
use std::fmt;
use std::ops;

// =========================================================================
// 1. Variable
// =========================================================================

/// A symbolic variable such as x, y, or t.
///
/// # Example
///
/// ```rust
/// use symbolic_math::expr::{Variable, Domain};
///
/// let x = Variable::new("x");
/// let n = Variable::with_domain("n", Domain::Integer);
/// assert_eq!(x.name, "x");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Variable {
    /// The variable name (e.g. "x").
    pub name: String,
    /// The domain of the variable.
    pub domain: Domain,
}

/// Domain metadata for a symbolic variable.
///
/// The current polynomial operations do not inspect this value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Domain {
    Real,
    Complex,
    Integer,
}

impl Variable {
    /// Create a real-domain variable with the given name.
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            domain: Domain::Real,
        }
    }

    /// Create a variable with a specific domain.
    pub fn with_domain(name: &str, domain: Domain) -> Self {
        Self {
            name: name.to_string(),
            domain,
        }
    }
}

impl fmt::Display for Variable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name)
    }
}

// =========================================================================
// 2. Constant
// =========================================================================

/// A named mathematical constant.
///
/// The value can be symbolic (π, e) or a specific number.
///
/// # Example
///
/// ```rust
/// use symbolic_math::expr::Constant;
///
/// let pi = Constant::pi();
/// let e = Constant::e();
/// let g = Constant::numeric("g", 9.80665);
///
/// assert!((pi.numeric_value() - std::f64::consts::PI).abs() < 1e-15);
/// ```
#[derive(Debug, Clone)]
pub struct Constant {
    /// Human-readable label.
    pub name: String,
    /// The constant's value.
    pub value: ConstantValue,
}

/// The value of a symbolic constant.
#[derive(Debug, Clone, Copy)]
pub enum ConstantValue {
    /// Archimedes' constant π.
    Pi,
    /// Euler's number e.
    E,
    /// A specific numeric value.
    Numeric(f64),
}

impl Constant {
    /// Create the constant π.
    pub fn pi() -> Self {
        Self {
            name: "π".to_string(),
            value: ConstantValue::Pi,
        }
    }

    /// Create the constant e.
    pub fn e() -> Self {
        Self {
            name: "e".to_string(),
            value: ConstantValue::E,
        }
    }

    /// Create a named numeric constant.
    pub fn numeric(name: &str, value: f64) -> Self {
        Self {
            name: name.to_string(),
            value: ConstantValue::Numeric(value),
        }
    }

    /// Return the numeric (f64) value of this constant.
    pub fn numeric_value(&self) -> f64 {
        match self.value {
            ConstantValue::Pi => std::f64::consts::PI,
            ConstantValue::E => std::f64::consts::E,
            ConstantValue::Numeric(v) => v,
        }
    }
}

impl fmt::Display for Constant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name)
    }
}

// =========================================================================
// 3. Term (monomial: coefficient × variable ^ exponent)
// =========================================================================

/// A single monomial: `coefficient × variable ^ exponent`.
///
/// # Example
///
/// ```rust
/// use symbolic_math::expr::{Variable, Term};
///
/// let x = Variable::new("x");
/// let t = Term::new(3.0, &x, 2);  // 3x²
/// assert_eq!(format!("{t}"), "3x²");
/// ```
#[derive(Debug, Clone)]
pub struct Term {
    /// Numeric coefficient.
    pub coefficient: f64,
    /// The variable name (stored as String for simplicity).
    pub var_name: String,
    /// Non-negative integer exponent.
    pub exponent: u32,
}

impl Term {
    /// Create a new monomial: `coefficient × variable ^ exponent`.
    pub fn new(coefficient: f64, variable: &Variable, exponent: u32) -> Self {
        Self {
            coefficient,
            var_name: variable.name.clone(),
            exponent,
        }
    }

    /// Return a new term with negated coefficient.
    pub fn negate(&self) -> Self {
        Self {
            coefficient: -self.coefficient,
            var_name: self.var_name.clone(),
            exponent: self.exponent,
        }
    }

    /// Return a new term scaled by `scalar`.
    pub fn scale(&self, scalar: f64) -> Self {
        Self {
            coefficient: self.coefficient * scalar,
            var_name: self.var_name.clone(),
            exponent: self.exponent,
        }
    }

    /// Evaluate this term at a given value of the variable.
    pub fn evaluate(&self, value: f64) -> f64 {
        self.coefficient * value.powi(self.exponent as i32)
    }
}

impl PartialEq for Term {
    fn eq(&self, other: &Self) -> bool {
        self.var_name == other.var_name
            && self.exponent == other.exponent
            && (self.coefficient - other.coefficient).abs() < 1e-15
    }
}

/// Format a superscript digit string for an exponent.
fn superscript(n: u32) -> String {
    let digits = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];
    if n == 0 {
        return "⁰".to_string();
    }
    let mut result = String::new();
    let s = n.to_string();
    for ch in s.chars() {
        let d = ch as usize - '0' as usize;
        result.push(digits[d]);
    }
    result
}

impl fmt::Display for Term {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let c = self.coefficient;
        match self.exponent {
            0 => write!(f, "{c}"),
            1 => {
                if c == 1.0 {
                    write!(f, "{}", self.var_name)
                } else if c == -1.0 {
                    write!(f, "-{}", self.var_name)
                } else {
                    write!(f, "{c}{}", self.var_name)
                }
            }
            e => {
                let sup = superscript(e);
                if c == 1.0 {
                    write!(f, "{}{sup}", self.var_name)
                } else if c == -1.0 {
                    write!(f, "-{}{sup}", self.var_name)
                } else {
                    write!(f, "{c}{}{sup}", self.var_name)
                }
            }
        }
    }
}

// =========================================================================
// 4. Polynomial
// =========================================================================

/// A polynomial in one variable, stored as an ordered list of terms
/// (descending exponent).
///
/// Like-degree terms are automatically combined on construction;
/// zero-coefficient terms are dropped.
///
/// # Example
///
/// ```rust
/// use symbolic_math::expr::*;
///
/// let x = Variable::new("x");
/// // 3x² - x + 5
/// let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
/// assert_eq!(format!("{p}"), "3x² - x + 5");
/// assert_eq!(p.degree(), Some(2));
/// assert_eq!(p.evaluate(2.0), 15.0);
/// ```
#[derive(Debug, Clone)]
pub struct Polynomial {
    /// The variable name.
    pub var_name: String,
    /// Terms in descending exponent order.
    pub terms: Vec<Term>,
}

impl Polynomial {
    /// Create a polynomial from a list of (coefficient, exponent) pairs.
    ///
    /// Like-degree terms are combined and zero-coefficient terms are dropped.
    /// Terms are sorted in descending exponent order.
    pub fn new(variable: &Variable, coeff_exp_pairs: Vec<(f64, u32)>) -> Self {
        let terms: Vec<Term> = coeff_exp_pairs
            .into_iter()
            .map(|(c, e)| Term::new(c, variable, e))
            .collect();
        Self::from_terms(&variable.name, terms)
    }

    /// Create a polynomial from a vector of `Term` objects.
    ///
    /// Combines like terms, drops zeros, sorts descending.
    pub fn from_terms(var_name: &str, terms: Vec<Term>) -> Self {
        let mut by_exp: HashMap<u32, f64> = HashMap::new();
        for t in &terms {
            *by_exp.entry(t.exponent).or_insert(0.0) += t.coefficient;
        }

        let mut sorted: Vec<Term> = by_exp
            .into_iter()
            .filter(|(_, c)| c.abs() > 1e-15)
            .map(|(e, c)| Term {
                coefficient: c,
                var_name: var_name.to_string(),
                exponent: e,
            })
            .collect();

        // `Reverse` flips the ordering, giving descending exponents.
        sorted.sort_by_key(|t| std::cmp::Reverse(t.exponent));

        Self {
            var_name: var_name.to_string(),
            terms: sorted,
        }
    }

    /// The zero polynomial (no terms).
    pub fn zero(variable: &Variable) -> Self {
        Self {
            var_name: variable.name.clone(),
            terms: Vec::new(),
        }
    }

    /// A constant polynomial.
    pub fn constant(variable: &Variable, value: f64) -> Self {
        Self::new(variable, vec![(value, 0)])
    }

    /// The identity polynomial (x).
    pub fn identity(variable: &Variable) -> Self {
        Self::new(variable, vec![(1.0, 1)])
    }

    /// Return `true` if this is the zero polynomial.
    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    /// The degree (highest exponent), or `None` for the zero polynomial.
    pub fn degree(&self) -> Option<u32> {
        self.terms.first().map(|t| t.exponent)
    }

    /// The leading (highest-degree) term, if any.
    pub fn leading_term(&self) -> Option<&Term> {
        self.terms.first()
    }

    /// Add two polynomials.
    ///
    /// # Panics
    ///
    /// Panics if the polynomials are in different variables.
    pub fn add(&self, other: &Polynomial) -> Polynomial {
        assert_eq!(
            self.var_name, other.var_name,
            "cannot add polynomials in different variables"
        );
        let mut all_terms = self.terms.clone();
        all_terms.extend(other.terms.iter().cloned());
        Polynomial::from_terms(&self.var_name, all_terms)
    }

    /// Negate a polynomial.
    pub fn negate(&self) -> Polynomial {
        let negated: Vec<Term> = self.terms.iter().map(|t| t.negate()).collect();
        Polynomial::from_terms(&self.var_name, negated)
    }

    /// Subtract another polynomial.
    pub fn subtract(&self, other: &Polynomial) -> Polynomial {
        self.add(&other.negate())
    }

    /// Multiply two polynomials.
    ///
    /// # Panics
    ///
    /// Panics if the polynomials are in different variables.
    pub fn multiply(&self, other: &Polynomial) -> Polynomial {
        assert_eq!(
            self.var_name, other.var_name,
            "cannot multiply polynomials in different variables"
        );
        let mut product_terms = Vec::new();
        for a in &self.terms {
            for b in &other.terms {
                product_terms.push(Term {
                    coefficient: a.coefficient * b.coefficient,
                    var_name: self.var_name.clone(),
                    exponent: a.exponent + b.exponent,
                });
            }
        }
        Polynomial::from_terms(&self.var_name, product_terms)
    }

    /// Scale by a scalar.
    pub fn scale(&self, scalar: f64) -> Polynomial {
        let scaled: Vec<Term> = self.terms.iter().map(|t| t.scale(scalar)).collect();
        Polynomial::from_terms(&self.var_name, scaled)
    }

    /// Evaluate the polynomial at a given value.
    ///
    /// # Example
    ///
    /// ```rust
    /// use symbolic_math::expr::*;
    ///
    /// let x = Variable::new("x");
    /// let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
    /// assert_eq!(p.evaluate(0.0), 5.0);
    /// assert_eq!(p.evaluate(1.0), 7.0);
    /// assert_eq!(p.evaluate(2.0), 15.0);
    /// ```
    pub fn evaluate(&self, value: f64) -> f64 {
        self.terms.iter().map(|t| t.evaluate(value)).sum()
    }
}

// ── Operator overloading ─────────────────────────────────────────────────

impl ops::Add for &Polynomial {
    type Output = Polynomial;
    fn add(self, rhs: &Polynomial) -> Polynomial {
        self.add(rhs)
    }
}

impl ops::Sub for &Polynomial {
    type Output = Polynomial;
    fn sub(self, rhs: &Polynomial) -> Polynomial {
        self.subtract(rhs)
    }
}

impl ops::Neg for &Polynomial {
    type Output = Polynomial;
    fn neg(self) -> Polynomial {
        self.negate()
    }
}

impl ops::Mul<f64> for &Polynomial {
    type Output = Polynomial;
    fn mul(self, rhs: f64) -> Polynomial {
        self.scale(rhs)
    }
}

impl ops::Mul<&Polynomial> for &Polynomial {
    type Output = Polynomial;
    fn mul(self, rhs: &Polynomial) -> Polynomial {
        self.multiply(rhs)
    }
}

// ── Display ──────────────────────────────────────────────────────────────

impl fmt::Display for Polynomial {
    /// Format the polynomial as a human-readable string.
    ///
    /// Uses `+` and `-` signs between terms, with Unicode superscripts.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.terms.is_empty() {
            return write!(f, "0");
        }

        for (i, term) in self.terms.iter().enumerate() {
            if i == 0 {
                // First term: print sign only if negative
                write!(f, "{term}")?;
            } else if term.coefficient < 0.0 {
                // Negative subsequent term: print " - abs(term)"
                let pos = term.negate();
                write!(f, " - {pos}")?;
            } else {
                write!(f, " + {term}")?;
            }
        }
        Ok(())
    }
}

impl PartialEq for Polynomial {
    fn eq(&self, other: &Self) -> bool {
        self.var_name == other.var_name
            && self.terms.len() == other.terms.len()
            && self
                .terms
                .iter()
                .zip(other.terms.iter())
                .all(|(a, b)| a == b)
    }
}

// =========================================================================
// 5. Integral
// =========================================================================

/// A bound for a definite integral (a number or a symbolic constant).
#[derive(Debug, Clone)]
pub enum Bound {
    /// A numeric bound.
    Numeric(f64),
    /// A symbolic constant bound (e.g. π).
    Symbolic(Constant),
}

impl Bound {
    /// Resolve the bound to a numeric value.
    pub fn numeric_value(&self) -> f64 {
        match self {
            Bound::Numeric(v) => *v,
            Bound::Symbolic(c) => c.numeric_value(),
        }
    }
}

impl fmt::Display for Bound {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Bound::Numeric(v) => {
                // Print integers without decimal point
                if *v == v.floor() && v.is_finite() {
                    write!(f, "{}", *v as i64)
                } else {
                    write!(f, "{v}")
                }
            }
            Bound::Symbolic(c) => write!(f, "{c}"),
        }
    }
}

/// Represents a definite or indefinite integral.
///
/// # Example
///
/// ```rust
/// use symbolic_math::expr::*;
///
/// let x = Variable::new("x");
/// let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
///
/// // Indefinite: ∫(3x² - x + 5) dx
/// let indef = Integral::indefinite(p.clone());
/// println!("{indef}");
///
/// // Definite: ∫₀¹(3x² - x + 5) dx
/// let def = Integral::definite(p, Bound::Numeric(0.0), Bound::Numeric(1.0));
/// println!("{def}");
/// ```
#[derive(Debug, Clone)]
pub struct Integral {
    /// The integrand (the expression being integrated).
    pub integrand: Polynomial,
    /// Lower bound (`None` for indefinite).
    pub lower: Option<Bound>,
    /// Upper bound (`None` for indefinite).
    pub upper: Option<Bound>,
}

impl Integral {
    /// Create an indefinite integral: ∫ f(x) dx
    pub fn indefinite(integrand: Polynomial) -> Self {
        Self {
            integrand,
            lower: None,
            upper: None,
        }
    }

    /// Create a definite integral: `∫[a,b] f(x) dx`
    pub fn definite(integrand: Polynomial, lower: Bound, upper: Bound) -> Self {
        Self {
            integrand,
            lower: Some(lower),
            upper: Some(upper),
        }
    }

    /// Returns `true` if this is a definite integral.
    pub fn is_definite(&self) -> bool {
        self.lower.is_some() && self.upper.is_some()
    }
}

impl fmt::Display for Integral {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let var = &self.integrand.var_name;
        let body = &self.integrand;
        match (&self.lower, &self.upper) {
            (Some(lo), Some(hi)) => {
                write!(f, "∫[{lo},{hi}]({body}) d{var}")
            }
            _ => {
                write!(f, "∫({body}) d{var}")
            }
        }
    }
}

// =========================================================================
// Tests
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_x() -> Variable {
        Variable::new("x")
    }

    #[test]
    fn test_variable_creation() {
        let x = Variable::new("x");
        assert_eq!(x.name, "x");
        assert_eq!(x.domain, Domain::Real);

        let n = Variable::with_domain("n", Domain::Integer);
        assert_eq!(n.domain, Domain::Integer);
    }

    #[test]
    fn test_constant_values() {
        let pi = Constant::pi();
        assert!((pi.numeric_value() - std::f64::consts::PI).abs() < 1e-15);

        let e = Constant::e();
        assert!((e.numeric_value() - std::f64::consts::E).abs() < 1e-15);

        let g = Constant::numeric("g", 9.80665);
        assert_eq!(g.numeric_value(), 9.80665);
    }

    #[test]
    fn test_term_display() {
        let x = make_x();
        assert_eq!(format!("{}", Term::new(3.0, &x, 2)), "3x²");
        assert_eq!(format!("{}", Term::new(-1.0, &x, 1)), "-x");
        assert_eq!(format!("{}", Term::new(5.0, &x, 0)), "5");
        assert_eq!(format!("{}", Term::new(1.0, &x, 3)), "x³");
        assert_eq!(format!("{}", Term::new(1.0, &x, 1)), "x");
    }

    #[test]
    fn test_polynomial_construction() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
        assert_eq!(p.degree(), Some(2));
        assert_eq!(p.terms.len(), 3);
        // Terms should be in descending order
        assert_eq!(p.terms[0].exponent, 2);
        assert_eq!(p.terms[1].exponent, 1);
        assert_eq!(p.terms[2].exponent, 0);
    }

    #[test]
    fn test_polynomial_combines_like_terms() {
        let x = make_x();
        // 3x² + 2x² should become 5x²
        let p = Polynomial::new(&x, vec![(3.0, 2), (2.0, 2)]);
        assert_eq!(p.terms.len(), 1);
        assert!((p.terms[0].coefficient - 5.0).abs() < 1e-15);
    }

    #[test]
    fn test_polynomial_drops_zeros() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(3.0, 2), (-3.0, 2), (1.0, 0)]);
        assert_eq!(p.terms.len(), 1);
        assert_eq!(p.terms[0].exponent, 0);
    }

    #[test]
    fn test_polynomial_display() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
        assert_eq!(format!("{p}"), "3x² - x + 5");

        let zero = Polynomial::zero(&x);
        assert_eq!(format!("{zero}"), "0");
    }

    #[test]
    fn test_polynomial_evaluate() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
        assert_eq!(p.evaluate(0.0), 5.0);
        assert_eq!(p.evaluate(1.0), 7.0);
        assert_eq!(p.evaluate(2.0), 15.0);
    }

    #[test]
    fn test_polynomial_add() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
        let q = Polynomial::new(&x, vec![(1.0, 1), (2.0, 0)]);
        let sum = &p + &q;
        // 3x² + (-1+1)x + (5+2) = 3x² + 7
        assert_eq!(format!("{sum}"), "3x² + 7");
    }

    #[test]
    fn test_polynomial_subtract() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
        let q = Polynomial::new(&x, vec![(1.0, 1), (2.0, 0)]);
        let diff = &p - &q;
        assert_eq!(format!("{diff}"), "3x² - 2x + 3");
    }

    #[test]
    fn test_polynomial_scale() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
        let scaled = &p * 2.0;
        assert_eq!(format!("{scaled}"), "6x² - 2x + 10");
    }

    #[test]
    fn test_polynomial_multiply() {
        let x = make_x();
        // (x + 1)(x - 1) = x² - 1
        let a = Polynomial::new(&x, vec![(1.0, 1), (1.0, 0)]);
        let b = Polynomial::new(&x, vec![(1.0, 1), (-1.0, 0)]);
        let product = &a * &b;
        assert_eq!(format!("{product}"), "x² - 1");
    }

    #[test]
    fn test_polynomial_negate() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1)]);
        let neg = -&p;
        assert_eq!(format!("{neg}"), "-3x² + x");
    }

    #[test]
    fn test_integral_display() {
        let x = make_x();
        let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
        let indef = Integral::indefinite(p.clone());
        assert_eq!(format!("{indef}"), "∫(3x² - x + 5) dx");

        let def = Integral::definite(p.clone(), Bound::Numeric(0.0), Bound::Numeric(1.0));
        assert_eq!(format!("{def}"), "∫[0,1](3x² - x + 5) dx");

        let pi_int = Integral::definite(p, Bound::Numeric(0.0), Bound::Symbolic(Constant::pi()));
        assert_eq!(format!("{pi_int}"), "∫[0,π](3x² - x + 5) dx");
    }

    #[test]
    #[should_panic]
    fn test_add_mixed_variables_rejected() {
        let x = make_x();
        let y = Variable::new("y");
        let p = Polynomial::new(&x, vec![(1.0, 1)]);
        let q = Polynomial::new(&y, vec![(1.0, 1)]);
        let _ = &p + &q;
    }

    #[test]
    fn test_convenience_constructors() {
        let x = make_x();
        assert!(Polynomial::zero(&x).is_zero());
        assert_eq!(format!("{}", Polynomial::constant(&x, 7.0)), "7");
        assert_eq!(format!("{}", Polynomial::identity(&x)), "x");
    }
}
