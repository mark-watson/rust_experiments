# Classic AI: Symbolic Mathematics

In 1961, James Slagle wrote SAINT — a computer program that solved integral calculus problems at the level of a first-year college student, using heuristic search and symbolic transformation rules. SAINT was one of the earliest demonstrations that computers could reason about mathematics, not merely compute it. The programs that followed — MACSYMA in 1968, Maple in 1980, Mathematica in 1988, Maxima today — grew into sophisticated computer algebra systems (CAS) capable of solving differential equations, factoring polynomials, computing limits, and manipulating expressions that no human could manage by hand.

Symbolic mathematics is **Symbolic AI** in its purest form: the computer manipulates formal expressions according to algebraic rules. Compare this to numerical methods like gradient descent or Monte Carlo simulation, which approximate a function at points. When you differentiate `3x^2 + 5x - 1`$, the symbolic answer is `6x + 5`$ — no numerical derivative approximation is involved. This implementation stores coefficients as `f64`, though, so its numeric coefficients and evaluated results still inherit floating-point limitations.

This matters in AI for several reasons:

- **Automatic differentiation**: Modern deep learning frameworks compute gradients of loss functions with respect to millions of parameters. Understanding symbolic differentiation — the mathematical foundation — illuminates how `torch.autograd` and JAX's `grad` work under the hood.
- **Equation solving**: Planning systems and constraint solvers often reduce to algebraic problems. Symbolic solvers find exact feasible regions rather than approximating them numerically.
- **Formal verification**: Safety-critical AI systems sometimes require mathematically proven guarantees about behavior. Symbolic reasoning about mathematical properties is the foundation of formal verification.
- **Hybrid AI**: The most recent frontier in AI research combines neural learning with symbolic reasoning — "neural-symbolic AI." These systems use neural networks to perceive and pattern-match, and symbolic engines to reason and plan with the patterns. Understanding both sides is essential.

In this chapter we build a symbolic mathematics library for polynomial algebra, differentiation, and integration. This project is ported from the Common Lisp `symbolic-math` engine.

The source code for this chapter is in the **symbolic-math** crate.


## Crate Dependencies

The **symbolic-math** crate has no external dependencies:

```toml
[package]
name = "symbolic-math"
version = "0.1.0"
edition = "2021"
```


## Designing the Expression Tree

Symbolic math systems represent mathematical expressions as tree structures — **expression trees** or **abstract syntax trees (ASTs)**. The leaf nodes are constants and variables; the internal nodes are operations (addition, multiplication, function application). Our system handles a restricted but useful subset: univariate polynomials.

We define the building blocks as value types that implement Rust's derive macros for the traits we need:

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

The `Domain` enum records whether a variable ranges over real numbers, complex numbers, or integers. In this implementation it is metadata only: no polynomial operation consults it, and the type system does not enforce domain-specific rules. The field is still useful as a place to record intent for future extensions.

A monomial (a single algebraic term like `3x^2`$) combines a coefficient, a variable name, and an exponent:

```rust
#[derive(Debug, Clone)]
pub struct Term {
    pub coefficient: f64,
    pub var_name: String,
    pub exponent: u32,
}
```

Using `u32` for the exponent rather than `i32` or `f64` enforces a mathematical invariant: polynomial exponents are non-negative integers. If we used `f64`, someone could accidentally create a term `x^{0.5}`$ (a square root), which is not a polynomial. The type system prevents this mistake without any runtime check.

A polynomial is a collection of terms in canonical (descending exponent) order:

```rust
#[derive(Debug, Clone)]
pub struct Polynomial {
    pub var_name: String,
    pub terms: Vec<Term>,
}
```

When building a polynomial, we automatically **combine like terms** (add coefficients of terms with the same exponent) and filter out zero terms. This normalization means that `x^2 + 2x^2`$ and `3x^2`$ are represented identically, which is essential for equality testing and readable output. We use a temporary `HashMap<u32, f64>` to accumulate coefficients by exponent, then convert to a sorted `Vec<Term>`.


## Operator Overloading in Rust

In languages like Common Lisp, math is written in prefix notation: `(+ p q)`. In Python or Java, the `+` operator is usually hardcoded to built-in numeric types. Rust lets us overload standard arithmetic operators by implementing traits from the `std::ops` module, enabling natural infix notation for our polynomial types.

Here is polynomial addition. The real work lives in an ordinary method, `Polynomial::add`, and the `Add` trait implementation simply forwards to it:

```rust
use std::ops;

impl Polynomial {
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
}

impl ops::Add for &Polynomial {
    type Output = Polynomial;
    fn add(self, rhs: &Polynomial) -> Polynomial {
        self.add(rhs)
    }
}
```

We implement `Add` for references (`&Polynomial`) rather than values (`Polynomial`). This is the idiomatic Rust choice because it allows adding polynomials without consuming them — the caller retains ownership of both operands and can use them again after the addition:

```rust
let sum = &p + &q; // p and q still owned by the caller
let difference = &p - &q; // can use p and q again
```

Implementing `Add`, `Sub`, `Mul`, and `Neg` (unary negation) for `&Polynomial` lets us write algebraic expressions in natural notation. The compiler generates the calls to these trait methods from the infix syntax — `&p + &q` compiles to `Add::add(&p, &q)`.

Notice that the trait method is also called `add`, and inside it `self.add(rhs)` calls the *inherent* method `Polynomial::add`, not the trait method again. When a type has an inherent method and a trait method with the same name, Rust's method lookup prefers the inherent one, so this is not infinite recursion. Keeping the logic in a named method means callers who prefer explicit method calls can write `p.add(&q)`, while everyone else gets `&p + &q`.

The signature `impl ops::Add for &Polynomial` has no explicit lifetime parameters. The compiler infers them (lifetime *elision*), and the `Output` type `Polynomial` is a freshly allocated value that owns its data, so it does not borrow from either input.


## Symbolic Differentiation

Differentiation is the core operation of this library. For polynomials, two rules cover all cases:

**Power rule**: `\frac{d}{dx}(c \cdot x^n) = n \cdot c \cdot x^{n-1}`$ for `n \ge 1`$

**Constant rule**: `\frac{d}{dx}(c) = 0`$ (constant terms vanish under differentiation)

We implement these at the term level, returning `None` when a term differentiates to zero (constant rule), and `Some(new_term)` for the power rule:

```rust
pub fn differentiate_term(term: &Term) -> Option<Term> {
    if term.exponent == 0 {
        None // constant term differentiates to zero; no term to add
    } else {
        Some(Term {
            coefficient: term.coefficient * term.exponent as f64,
            var_name: term.var_name.clone(),
            exponent: term.exponent - 1,
        })
    }
}
```

Returning `Option<Term>` rather than a zero-coefficient `Term` is an important design choice. It keeps the polynomial representation in normalized form — we never generate zero-coefficient terms that would clutter the output. The `filter_map` adaptor below exploits this by automatically discarding `None` results:

```rust
pub fn differentiate(poly: &Polynomial) -> Polynomial {
    // `from_terms` already normalises the empty case to the zero polynomial.
    let new_terms: Vec<Term> = poly.terms.iter().filter_map(differentiate_term).collect();
    Polynomial::from_terms(&poly.var_name, new_terms)
}
```

`filter_map` applies `differentiate_term` to each term and discards `None` results in a single pass, without allocating a temporary vector for the intermediate `Option` values. We can pass the function name `differentiate_term` directly instead of writing the closure `|t| differentiate_term(t)`, because its signature already matches. If every term was a constant, `new_terms` is empty and `from_terms` returns the zero polynomial, so no special case is needed.

Higher-order derivatives are computed by repeated application — an elegant use of recursion that mirrors the mathematical definition:

```rust
pub fn differentiate_n(poly: &Polynomial, n: u32) -> Polynomial {
    if n == 0 {
        poly.clone()
    } else {
        differentiate_n(&differentiate(poly), n - 1)
    }
}
```

The base case (`n = 0`$) returns the original polynomial. For `n > 0`$, we differentiate once and recurse with `n - 1`$, so the call depth is exactly `n`. For a polynomial of degree `d`$, the `d+1`$-th derivative is always zero, but the function does not detect that zero and return early; further derivatives still perform the remaining recursive calls.


## Symbolic Integration

Integration is the reverse of differentiation. The **reverse power rule** states:

```$
\int c \cdot x^n \, dx = \frac{c}{n+1} \cdot x^{n+1} + C
```

Unlike differentiation (which always has a closed-form solution for polynomials), integration over more general functions can be impossible to express symbolically. For polynomials, though, integration is straightforward:

```rust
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

pub fn integrate(poly: &Polynomial) -> Polynomial {
    // `from_terms` already normalises the empty case to the zero polynomial.
    let new_terms: Vec<Term> = poly.terms.iter().map(integrate_term).collect();
    Polynomial::from_terms(&poly.var_name, new_terms)
}
```

Note that integration always produces a term (unlike differentiation, which can produce `None` for constants), so we use `map` instead of `filter_map`.

`checked_add(1)` returns `None` instead of silently wrapping around if the exponent is already the largest `u32`. In a debug build plain `+ 1` would panic on overflow, but in a release build it would wrap to 0 and quietly produce a wrong answer; `checked_add` plus `expect` makes the failure explicit in both.

For definite integrals, we apply the **Fundamental Theorem of Calculus**:

```$
\int_{a}^{b} f(x) \, dx = F(b) - F(a)
```

where `F`$ is the antiderivative:

```rust
pub fn evaluate_definite(poly: &Polynomial, lower: &Bound, upper: &Bound) -> f64 {
    let antideriv = integrate(poly);
    let a = lower.numeric_value();
    let b = upper.numeric_value();
    antideriv.evaluate(b) - antideriv.evaluate(a)
}
```

The `Bound` type allows bounds to be specified as numeric values or as symbolic constants like `\pi`$ or `e`$, resolved to `f64` when evaluation is needed. This is the point where symbolic and numeric computation meet: we manipulate the expression symbolically to produce the antiderivative, then evaluate numerically at the bounds.


## Running the Demonstration Tests

Execute the integration tests to observe the algebra:

```bash
cargo test -p symbolic-math -- --nocapture
```

An excerpt from the output of `demo_polynomial_arithmetic`:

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

The `Display` implementation formats polynomials with Unicode superscripts (`x³`, `x²`) and handles sign correctly (subtracting a negative term shows addition). The like-term combination shows the normalization working: building from six raw terms automatically produces the canonical three-term form.


## Wrap-up

The symbolic math crate demonstrates something fundamental about what software engineering is: modeling a domain precisely enough that the program can reason correctly about it. We modeled polynomials as sorted, normalized sequences of terms, domains as an enum with three cases, and differentiation as a term-level transformation that returns `None` for constants. Some invariants, such as non-negative exponents, are enforced by the types. Others, such as canonical term order, depend on the constructors; because the fields are public, callers can bypass them.

The patterns here — `Option<T>` returns for operations that may produce nothing, `filter_map` to process and discard in one pass, operator overloading for readable mathematical notation, recursive functions for recursive mathematical definitions — appear everywhere in Rust code that models structured domains.

Symbolic AI has experienced a renaissance in the past decade. Modern large language models excel at pattern recognition but struggle with logical consistency and formal reasoning. Hybrid systems that combine neural perception with symbolic reasoning — programs where a neural network identifies what the problem is and a symbolic engine computes the correct answer — are an active research frontier. Understanding how to implement both sides is a genuine competitive advantage for an AI engineer.

The next chapter connects our Rust programs to the world's largest public knowledge graph via SPARQL queries. We will retrieve structured, verifiable facts from DBpedia and Wikidata — billions of triples representing human knowledge — and use them as a reliable factual substrate for AI applications that need to know what is true.
