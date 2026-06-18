# Classic AI: Symbolic Mathematics

While numerical computation is used to solve equations and approximate derivatives, symbolic mathematics focuses on manipulating algebraic expressions in their symbolic form — similar to how humans perform algebra with pencil and paper. This is a classic area of Symbolic AI, providing exact answers without numerical rounding errors.

In this chapter, we build a symbolic mathematics library for polynomial algebra, differentiation, and integration. This project is ported from the Common Lisp `symbolic-math` engine. We will explore how to model mathematical terms using enums and structs, overload operators for clean notation, and implement recursive rules like the power rule.

The source code for this chapter is in the **symbolic-math** crate.


## Crate Dependencies

The **symbolic-math** crate has no external dependencies. It is written using the Rust standard library:

```toml
[package]
name = "symbolic-math"
version = "0.1.0"
edition = "2021"
```


## Designing the Expression Tree

We represent algebraic structures using value structs and enums. We define `Variable` and `Constant` structures:

```rust
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Variable {
    pub name: String,
    pub domain: Domain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Domain {
    Real,
    Complex,
    Integer,
}

#[derive(Debug, Clone)]
pub struct Constant {
    pub name: String,
    pub value: ConstantValue,
}

#[derive(Debug, Clone, Copy)]
pub enum ConstantValue {
    Pi,
    E,
    Numeric(f64),
}
```

A monomial (a single term) is defined by its coefficient, variable name, and non-negative integer exponent:

```rust
#[derive(Debug, Clone)]
pub struct Term {
    pub coefficient: f64,
    pub var_name: String,
    pub exponent: u32,
}
```

A polynomial is a collection of terms sorted in descending order of their exponents:

```rust
#[derive(Debug, Clone)]
pub struct Polynomial {
    pub var_name: String,
    pub terms: Vec<Term>,
}
```

When building a polynomial, we automatically combine "like terms" (terms with the same exponent) and filter out terms with zero coefficients to keep the expression in normalized form. We use a `HashMap` in the constructor to perform this combination.


## Operator Overloading in Rust

In languages like Lisp, math is written in prefix notation, e.g., `(+ p q)`. In Rust, we can overload standard arithmetic operators (like `+`, `-`, and `*`) by implementing traits from the `std::ops` module. This lets us write algebra using normal infix notation.

Here is the implementation of polynomial addition:

```rust
use std::ops::Add;

impl<'a, 'b> Add<&'b Polynomial> for &'a Polynomial {
    type Output = Polynomial;

    fn add(self, other: &'b Polynomial) -> Self::Output {
        assert_eq!(self.var_name, other.var_name, "Variable mismatch in addition");
        let mut combined_terms = self.terms.clone();
        combined_terms.extend(other.terms.clone());
        Polynomial::from_terms(&self.var_name, combined_terms)
    }
}
```

By implementing `Add` for references (`&Polynomial`), we can add polynomials together without losing ownership of the original variables:

```rust
let sum = &p + &q;
```


## Symbolic Differentiation

Symbolic differentiation is the process of applying mathematical derivative rules to an expression. For polynomials, the core rule is the **power rule**:

$$\frac{d}{dx}(c \cdot x^n) = n \cdot c \cdot x^{n-1} \quad (\text{for } n \ge 1)$$

$$\frac{d}{dx}(c) = 0 \quad (\text{for constant } n = 0)$$

We implement this at the term level:

```rust
pub fn differentiate_term(term: &Term) -> Option<Term> {
    if term.exponent == 0 {
        None // constant term differentiates to zero
    } else {
        Some(Term {
            coefficient: term.coefficient * term.exponent as f64,
            var_name: term.var_name.clone(),
            exponent: term.exponent - 1,
        })
    }
}
```

And apply it across the polynomial using `filter_map` to drop zero-terms:

```rust
pub fn differentiate(poly: &Polynomial) -> Polynomial {
    let new_terms: Vec<Term> = poly
        .terms
        .iter()
        .filter_map(|t| differentiate_term(t))
        .collect();

    if new_terms.is_empty() {
        Polynomial::zero_with_name(&poly.var_name)
    } else {
        Polynomial::from_terms(&poly.var_name, new_terms)
    }
}
```

Higher-order derivatives are calculated recursively:

```rust
pub fn differentiate_n(poly: &Polynomial, n: u32) -> Polynomial {
    if n == 0 {
        poly.clone()
    } else {
        differentiate_n(&differentiate(poly), n - 1)
    }
}
```


## Symbolic Integration

Integration is the reverse process of differentiation. The **reverse power rule** is:

$$\int c \cdot x^n dx = \frac{c}{n+1} \cdot x^{n+1} + C$$

We implement this in the `integ` module:

```rust
pub fn integrate_term(term: &Term) -> Term {
    let new_exp = term.exponent + 1;
    let new_coef = term.coefficient / new_exp as f64;
    Term {
        coefficient: new_coef,
        var_name: term.var_name.clone(),
        exponent: new_exp,
    }
}

pub fn integrate(poly: &Polynomial) -> Polynomial {
    let new_terms: Vec<Term> = poly.terms.iter().map(|t| integrate_term(t)).collect();
    Polynomial::from_terms(&poly.var_name, new_terms)
}
```

To evaluate a definite integral numerically, we implement the **Fundamental Theorem of Calculus**:

$$\int_{a}^{b} f(x) dx = F(b) - F(a)$$

Where $F$ is the antiderivative:

```rust
pub fn evaluate_definite(poly: &Polynomial, lower: &Bound, upper: &Bound) -> f64 {
    let antideriv = integrate(poly);
    let a = lower.numeric_value();
    let b = upper.numeric_value();
    antideriv.evaluate(b) - antideriv.evaluate(a)
}
```


## Running the Demonstration Tests

We can execute the integration tests to observe the algebra printout:

```bash
cargo test -p symbolic-math -- --nocapture
```

Let's look at the logged output from `demo_polynomial_arithmetic`:

```text
======================================================================
  POLYNOMIAL ARITHMETIC
======================================================================

--- Addition and Subtraction ---

a     = 2x³ + 3x - 1
b     = x³ - 3x + 4
a + b = 3x³ + 3
a - b = x³ + 6x - 5
-a    = -2x³ - 3x + 1

--- Multiplication ---

f = x + 1
g = x - 1
f · g = x² - 1
(x + 1)² = x² + 2x + 1

--- Like-term Combination ---

Building polynomial from: 3x² + 2x² - x + 4x - 5 + 3
Result: 5x² + 3x - 2  (automatically combined like terms)
```

The system automatically combines variables, formats terms with unicode exponents (`x³`, `x²`), and structures signs cleanly.


## Wrap-up

The **symbolic-math** crate demonstrates:

- Modeling mathematical structures using value enums and structs.
- Implementing operator overloading using traits like `Add`, `Sub`, and `Mul`.
- Designing differentiation and integration rules using recursion and iterator functions.

Next, we look at calling SPARQL endpoints to retrieve semantic web data.
