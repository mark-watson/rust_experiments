# symbolic-math

A symbolic mathematics library, ported from Common Lisp `symbolic-math`.

Provides data structures and operations for symbolic polynomial algebra,
differentiation, and integration — all with zero external dependencies.

## Rust Concepts Covered

| Concept | Where |
|---------|-------|
| Operator overloading (`Add`, `Sub`, `Neg`, `Mul`) | `Polynomial` arithmetic with `&p + &q`, `&p * 2.0` |
| `Display` trait | Unicode math notation: `3x² - x + 5`, `∫[0,π](…) dx` |
| `HashMap` | Combining like terms during normalisation |
| Enums with data | `ConstantValue`, `Bound`, `Domain` |
| `#[derive]` traits | `Clone`, `Debug`, `PartialEq` for value semantics |
| Immutable value types | All operations return new structs |
| `filter_map` | Power rule drops constant terms |
| Recursion | Higher-order derivatives/antiderivatives |

## Modules

### `expr` — Core Data Structures

| Type | Description |
|------|-------------|
| `Variable` | Symbolic variable (x, y, t) with domain |
| `Constant` | Named constant (π, e, or numeric) |
| `Term` | Monomial: `coefficient × variable ^ exponent` |
| `Polynomial` | Ordered list of terms, auto-normalised |
| `Integral` | Definite or indefinite integral |

### `diff` — Symbolic Differentiation

| Function | Description |
|----------|-------------|
| `differentiate(poly)` | First derivative (power + sum rule) |
| `differentiate_n(poly, n)` | n-th derivative |
| `gradient_at(poly, value)` | Numerical slope at a point |
| `critical_point_p(poly, value, tol)` | Is `value` a critical point? |

### `integ` — Symbolic Integration

| Function | Description |
|----------|-------------|
| `integrate(poly)` | Antiderivative (reverse power rule) |
| `integrate_n(poly, n)` | n-th iterated antiderivative |
| `evaluate_definite(poly, lower, upper)` | ∫[a,b] f dx via FTC |
| `evaluate_integral(integral)` | Evaluate an `Integral` struct |

## Build & Test

```bash
# Unit tests (fast)
cargo test -p symbolic-math

# With output — see symbolic math in action
cargo test -p symbolic-math -- --nocapture

# Run only the demo tests with output
cargo test -p symbolic-math --test demo_tests -- --nocapture
```

## Example

```rust
use symbolic_math::expr::*;
use symbolic_math::diff;
use symbolic_math::integ;

let x = Variable::new("x");

// Build  3x² - x + 5
let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
println!("p   = {p}");                          // 3x² - x + 5

// Differentiate
let dp = diff::differentiate(&p);
println!("p'  = {dp}");                          // 6x - 1

// Integrate
let ip = integ::integrate(&p);
println!("∫p  = {ip}");                          // x³ - 0.5x² + 5x

// Evaluate definite integral
let area = integ::evaluate_definite(
    &p,
    &Bound::Numeric(0.0),
    &Bound::Numeric(1.0),
);
println!("∫₀¹ p dx = {area}");                   // 5.5

// Operator overloading
let q = Polynomial::new(&x, vec![(1.0, 1), (2.0, 0)]);
println!("p + q = {}", &p + &q);                // 3x² + 7
println!("p · q = {}", &p * &q);                // 3x³ + 5x² + 3x + 10
```

## Source

Ported from [loving-common-lisp/src/symbolic-math](https://github.com/mark-watson/loving-common-lisp).

## License

Copyright Mark Watson. Apache 2 License.
