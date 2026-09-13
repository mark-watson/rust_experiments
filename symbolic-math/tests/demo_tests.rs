//! Integration tests with detailed printouts demonstrating symbolic math.
//!
//! Run with: cargo test -p symbolic-math -- --nocapture

use symbolic_math::diff;
use symbolic_math::expr::*;
use symbolic_math::integ;

// =========================================================================
// Data structures and basic operations
// =========================================================================

#[test]
fn demo_data_layer_smoke_test() {
    println!("\n{}", "=".repeat(70));
    println!("  SYMBOLIC MATH: Data Layer Smoke Test");
    println!("{}\n", "=".repeat(70));

    let x = Variable::new("x");

    // Build  3x² - x + 5
    let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);

    // Build  x + 2
    let q = Polynomial::new(&x, vec![(1.0, 1), (2.0, 0)]);

    let sum = &p + &q;
    let diff = &p - &q;
    let scaled = &p * 2.0;

    println!("p         : {p}");
    println!("q         : {q}");
    println!("p + q     : {sum}");
    println!("p - q     : {diff}");
    println!("2 · p     : {scaled}");
    println!("degree(p) : {:?}", p.degree());
    println!("p(0)      : {}", p.evaluate(0.0));
    println!("p(1)      : {}", p.evaluate(1.0));
    println!("p(2)      : {}", p.evaluate(2.0));

    let indef = Integral::indefinite(p.clone());
    let def = Integral::definite(p.clone(), Bound::Numeric(0.0), Bound::Numeric(1.0));
    let pi_int = Integral::definite(
        p.clone(),
        Bound::Numeric(0.0),
        Bound::Symbolic(Constant::pi()),
    );

    println!("indef     : {indef}");
    println!("def       : {def}");
    println!("pi-int    : {pi_int}");
    println!();

    assert_eq!(format!("{p}"), "3x² - x + 5");
    assert_eq!(format!("{q}"), "x + 2");
    assert_eq!(format!("{sum}"), "3x² + 7");
    assert_eq!(format!("{diff}"), "3x² - 2x + 3");
    assert_eq!(format!("{scaled}"), "6x² - 2x + 10");
    assert_eq!(p.evaluate(0.0), 5.0);
    assert_eq!(p.evaluate(1.0), 7.0);
    assert_eq!(p.evaluate(2.0), 15.0);
}

#[test]
fn demo_polynomial_arithmetic() {
    println!("\n{}", "=".repeat(70));
    println!("  POLYNOMIAL ARITHMETIC");
    println!("{}\n", "=".repeat(70));

    let x = Variable::new("x");

    println!("--- Addition and Subtraction ---\n");
    let a = Polynomial::new(&x, vec![(2.0, 3), (3.0, 1), (-1.0, 0)]);
    let b = Polynomial::new(&x, vec![(1.0, 3), (-3.0, 1), (4.0, 0)]);
    println!("a     = {a}");
    println!("b     = {b}");
    println!("a + b = {}", &a + &b);
    println!("a - b = {}", &a - &b);
    println!("-a    = {}", -&a);
    println!();

    println!("--- Multiplication ---\n");
    let f = Polynomial::new(&x, vec![(1.0, 1), (1.0, 0)]); // x + 1
    let g = Polynomial::new(&x, vec![(1.0, 1), (-1.0, 0)]); // x - 1
    println!("f = {f}");
    println!("g = {g}");
    println!("f · g = {}", &f * &g); // x² - 1
    println!();

    // (x + 1)² = x² + 2x + 1
    let f_squared = &f * &f;
    println!("({f})² = {f_squared}");
    println!();

    // (x - 1)(x² + x + 1) = x³ - 1
    let h = Polynomial::new(&x, vec![(1.0, 2), (1.0, 1), (1.0, 0)]);
    println!("h     = {h}");
    println!("g · h = {}", &g * &h); // x³ - 1
    println!();

    println!("--- Scaling ---\n");
    let p = Polynomial::new(&x, vec![(1.0, 2), (-3.0, 1), (2.0, 0)]);
    println!("p     = {p}");
    println!("3 · p = {}", &p * 3.0);
    println!("-1 · p = {}", &p * -1.0);
    println!();

    println!("--- Like-term Combination ---\n");
    println!("Building polynomial from: 3x² + 2x² - x + 4x - 5 + 3");
    let combined = Polynomial::new(
        &x,
        vec![(3.0, 2), (2.0, 2), (-1.0, 1), (4.0, 1), (-5.0, 0), (3.0, 0)],
    );
    println!("Result: {combined}  (automatically combined like terms)");
    println!();
}

#[test]
fn demo_polynomial_evaluation_table() {
    println!("\n{}", "=".repeat(70));
    println!("  POLYNOMIAL EVALUATION TABLE");
    println!("{}\n", "=".repeat(70));

    let x = Variable::new("x");

    let polynomials: Vec<(&str, Polynomial)> = vec![
        (
            "p(x) = x² - 4",
            Polynomial::new(&x, vec![(1.0, 2), (-4.0, 0)]),
        ),
        (
            "q(x) = x³ - 6x² + 11x - 6",
            Polynomial::new(&x, vec![(1.0, 3), (-6.0, 2), (11.0, 1), (-6.0, 0)]),
        ),
        (
            "r(x) = 2x⁴ - x² + 3",
            Polynomial::new(&x, vec![(2.0, 4), (-1.0, 2), (3.0, 0)]),
        ),
    ];

    let values = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0];

    for (label, poly) in &polynomials {
        println!("{label}");
        print!("  x    :");
        for v in &values {
            print!("  {:>7.1}", v);
        }
        println!();
        print!("  f(x) :");
        for v in &values {
            print!("  {:>7.1}", poly.evaluate(*v));
        }
        println!("\n");

        // Find roots (where f(x) changes sign)
        let mut roots = Vec::new();
        for i in 0..values.len() - 1 {
            let a = poly.evaluate(values[i]);
            let b = poly.evaluate(values[i + 1]);
            if a * b < 0.0 {
                // Linear interpolation for approximate root
                let root = values[i] - a * (values[i + 1] - values[i]) / (b - a);
                roots.push(root);
            } else if a.abs() < 1e-10 {
                roots.push(values[i]);
            }
        }
        if !roots.is_empty() {
            print!("  Approximate roots:");
            for r in &roots {
                print!(" x ≈ {:.3}", r);
            }
            println!("\n");
        }
    }
}

// =========================================================================
// Differentiation demonstrations
// =========================================================================

#[test]
fn demo_differentiation_smoke_test() {
    println!("\n{}", "=".repeat(70));
    println!("  SYMBOLIC DIFFERENTIATION: Smoke Test");
    println!("{}\n", "=".repeat(70));

    let x = Variable::new("x");

    // p = 3x² - x + 5
    let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
    let dp = diff::differentiate(&p);
    let ddp = diff::differentiate(&dp);
    let dddp = diff::differentiate(&ddp);

    println!("p            : {p}");
    println!("p'           : {dp}");
    println!("p''          : {ddp}");
    println!("p'''         : {dddp}");
    println!();

    // q = x⁴ - 2x³ + x
    let q = Polynomial::new(&x, vec![(1.0, 4), (-2.0, 3), (1.0, 1)]);
    let dq = diff::differentiate(&q);
    let ddq = diff::differentiate_n(&q, 2);

    println!("q            : {q}");
    println!("q'           : {dq}");
    println!("q'' (via n=2): {ddq}");
    println!();

    println!(
        "gradient_at(p, 0) = {}  (expected -1)",
        diff::gradient_at(&p, 0.0)
    );
    println!(
        "gradient_at(p, 1) = {}  (expected 5)",
        diff::gradient_at(&p, 1.0)
    );
    println!(
        "critical_point(p, 1/6) = {}  (expected true)",
        diff::critical_point_p(&p, 1.0 / 6.0, 1e-9)
    );
    println!(
        "critical_point(p, 0)   = {}  (expected false)",
        diff::critical_point_p(&p, 0.0, 1e-9)
    );
    println!();

    assert_eq!(format!("{dp}"), "6x - 1");
    assert_eq!(format!("{ddp}"), "6");
    assert!(dddp.is_zero());
    assert_eq!(diff::gradient_at(&p, 0.0), -1.0);
}

#[test]
fn demo_derivative_chain() {
    println!("\n{}", "=".repeat(70));
    println!("  SUCCESSIVE DERIVATIVES: Watching a Polynomial Vanish");
    println!("{}\n", "=".repeat(70));

    let x = Variable::new("x");

    // High-degree polynomial: x⁵ - 3x⁴ + 2x³ - 7x + 4
    let p = Polynomial::new(&x, vec![(1.0, 5), (-3.0, 4), (2.0, 3), (-7.0, 1), (4.0, 0)]);

    println!("Starting polynomial: {p}");
    println!("Degree: {:?}\n", p.degree());

    let mut current = p;
    for i in 1..=6 {
        current = diff::differentiate(&current);
        let _label = match i {
            1 => "f'  ".to_string(),
            2 => "f'' ".to_string(),
            3 => "f'''".to_string(),
            _ => format!(
                "f{}",
                "(iv)"
                    .repeat(i as usize - 3)
                    .chars()
                    .take(4)
                    .collect::<String>()
            ),
        };
        let deg = current.degree().map_or("∅".to_string(), |d| d.to_string());
        if current.is_zero() {
            println!("  d{i}/dx{i} = 0  (degree: {deg})  ← polynomial has vanished!");
            break;
        } else {
            println!("  d{i}/dx{i} = {current}  (degree: {deg})");
        }
    }
    println!();
    println!("A degree-n polynomial becomes zero after n+1 differentiations.\n");
}

#[test]
fn demo_critical_points_analysis() {
    println!("\n{}", "=".repeat(70));
    println!("  CRITICAL POINTS AND EXTREMA ANALYSIS");
    println!("{}\n", "=".repeat(70));

    let x = Variable::new("x");

    // p(x) = x³ - 3x + 2  → p'(x) = 3x² - 3 = 3(x² - 1) = 3(x-1)(x+1)
    let p = Polynomial::new(&x, vec![(1.0, 3), (-3.0, 1), (2.0, 0)]);
    let dp = diff::differentiate(&p);
    let ddp = diff::differentiate(&dp);

    println!("f(x)  = {p}");
    println!("f'(x) = {dp}");
    println!("f''(x) = {ddp}\n");

    // Critical points where f'(x) = 0: x = ±1
    let test_points = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0];
    println!("  x       f(x)      f'(x)     f''(x)     Classification");
    println!("  ─────   ─────     ─────     ──────     ──────────────");

    for v in &test_points {
        let fv = p.evaluate(*v);
        let fpv = dp.evaluate(*v);
        let fppv = ddp.evaluate(*v);

        let classification = if fpv.abs() < 1e-6 {
            if fppv > 0.0 {
                "← LOCAL MINIMUM"
            } else if fppv < 0.0 {
                "← LOCAL MAXIMUM"
            } else {
                "← INFLECTION POINT"
            }
        } else {
            ""
        };

        println!(
            "  {:+5.1}   {:+7.2}   {:+7.2}   {:+8.2}     {classification}",
            v, fv, fpv, fppv
        );
    }
    println!();
    println!("The second derivative test identifies x = -1 as a local maximum");
    println!("(f''(-1) = -6 < 0) and x = 1 as a local minimum (f''(1) = 6 > 0).\n");
}

// =========================================================================
// Integration demonstrations
// =========================================================================

#[test]
fn demo_integration_smoke_test() {
    println!("\n{}", "=".repeat(70));
    println!("  SYMBOLIC INTEGRATION: Smoke Test");
    println!("{}\n", "=".repeat(70));

    let x = Variable::new("x");

    // p = 3x² - x + 5
    let p = Polynomial::new(&x, vec![(3.0, 2), (-1.0, 1), (5.0, 0)]);
    let ip = integ::integrate(&p);
    let iip = integ::integrate_n(&p, 2);

    // q = 6x + 2
    let q = Polynomial::new(&x, vec![(6.0, 1), (2.0, 0)]);
    let iq = integ::integrate(&q);

    println!("p              : {p}");
    println!("∫p dx          : {ip}");
    println!("∫∫p dx dx      : {iip}");
    println!();
    println!("q              : {q}");
    println!("∫q dx          : {iq}");
    println!();

    // Definite integrals
    let def_01 = integ::evaluate_definite(&p, &Bound::Numeric(0.0), &Bound::Numeric(1.0));
    let def_q_01 = integ::evaluate_definite(&q, &Bound::Numeric(0.0), &Bound::Numeric(1.0));
    let def_pi =
        integ::evaluate_definite(&p, &Bound::Numeric(0.0), &Bound::Symbolic(Constant::pi()));

    println!("∫₀¹  p dx      : {def_01}  (expected 5.5)");
    println!("∫₀¹  q dx      : {def_q_01}  (expected 5.0)");
    println!("∫₀^π p dx      : {:.6}", def_pi);
    println!();

    // Display integral notation
    let indef_shell = integ::make_indefinite_integral(&p);
    let def_shell = integ::make_definite_integral(&p, Bound::Numeric(0.0), Bound::Numeric(1.0));
    let pi_shell =
        integ::make_definite_integral(&p, Bound::Numeric(0.0), Bound::Symbolic(Constant::pi()));

    println!("indef shell    : {indef_shell}");
    println!("def [0,1]      : {def_shell}");
    println!("def [0,π]      : {pi_shell}");
    println!();

    assert!((def_01 - 5.5).abs() < 1e-10);
    assert!((def_q_01 - 5.0).abs() < 1e-10);
}

#[test]
fn demo_fundamental_theorem_of_calculus() {
    println!("\n{}", "=".repeat(70));
    println!("  THE FUNDAMENTAL THEOREM OF CALCULUS");
    println!("{}\n", "=".repeat(70));

    let x = Variable::new("x");

    println!("The FTC says: if F(x) = ∫ f(x) dx, then F'(x) = f(x).");
    println!("Let's verify this for several polynomials:\n");

    let polys: Vec<(&str, Polynomial)> = vec![
        ("x²", Polynomial::new(&x, vec![(1.0, 2)])),
        (
            "3x³ - 2x + 1",
            Polynomial::new(&x, vec![(3.0, 3), (-2.0, 1), (1.0, 0)]),
        ),
        ("x⁵ - x", Polynomial::new(&x, vec![(1.0, 5), (-1.0, 1)])),
        ("7", Polynomial::new(&x, vec![(7.0, 0)])),
    ];

    for (label, f) in &polys {
        let big_f = integ::integrate(f);
        let f_prime = diff::differentiate(&big_f);

        println!("f(x) = {label}");
        println!("  F(x)  = ∫f dx = {big_f}");
        println!("  F'(x) = {f_prime}");

        // Check if F'(x) == f(x) by evaluating at several points
        let mut ok = true;
        for v in &[-2.0, -1.0, 0.0, 1.0, 2.0, 3.0] {
            if (f.evaluate(*v) - f_prime.evaluate(*v)).abs() > 1e-10 {
                ok = false;
                break;
            }
        }
        println!("  F'(x) = f(x)? {} ✓\n", if ok { "YES" } else { "NO ✗" });
    }

    println!("Part 2: ∫[a,b] f(x) dx = F(b) - F(a)\n");

    let f = Polynomial::new(&x, vec![(1.0, 2)]); // x²
    for (a, b) in &[(0.0, 1.0), (0.0, 2.0), (-1.0, 1.0), (1.0, 3.0)] {
        let result = integ::evaluate_definite(&f, &Bound::Numeric(*a), &Bound::Numeric(*b));
        let exact = b.powi(3) / 3.0 - a.powi(3) / 3.0;
        println!(
            "  ∫[{a},{b}] x² dx = {:.6}  (exact: {:.6}, error: {:.2e})",
            result,
            exact,
            (result - exact).abs()
        );
    }
    println!();
}

#[test]
fn demo_differentiation_integration_inverse() {
    println!("\n{}", "=".repeat(70));
    println!("  DIFFERENTIATION AND INTEGRATION ARE INVERSES");
    println!("{}\n", "=".repeat(70));

    let x = Variable::new("x");

    println!("For any polynomial f(x), d/dx(∫ f(x) dx) = f(x).\n");

    let polys = vec![
        Polynomial::new(&x, vec![(1.0, 0)]),                      // 1
        Polynomial::new(&x, vec![(1.0, 1)]),                      // x
        Polynomial::new(&x, vec![(1.0, 2)]),                      // x²
        Polynomial::new(&x, vec![(2.0, 3), (-1.0, 1), (4.0, 0)]), // 2x³ - x + 4
        Polynomial::new(&x, vec![(1.0, 5), (-3.0, 2), (7.0, 0)]), // x⁵ - 3x² + 7
    ];

    for f in &polys {
        let integrated = integ::integrate(f);
        let back = diff::differentiate(&integrated);

        // Verify at a test point
        let test_val = 2.5;
        let original = f.evaluate(test_val);
        let roundtrip = back.evaluate(test_val);
        let match_str = if (original - roundtrip).abs() < 1e-10 {
            "✓"
        } else {
            "✗"
        };

        println!("  f(x) = {f}");
        println!("  ∫f dx = {integrated}");
        println!("  d/dx(∫f dx) = {back}  {match_str}");
        println!();
    }

    println!("Note: The reverse (∫ d/dx f(x) dx = f(x) + C) only holds up to");
    println!("a constant of integration, which our library omits.\n");
}

// =========================================================================
// Polynomial multiplication and factoring
// =========================================================================

#[test]
fn demo_polynomial_identities() {
    println!("\n{}", "=".repeat(70));
    println!("  FAMOUS POLYNOMIAL IDENTITIES");
    println!("{}\n", "=".repeat(70));

    let x = Variable::new("x");

    // (a + b)² = a² + 2ab + b²
    println!("--- Binomial Square: (x + a)² ---\n");
    for a in [1.0, 2.0, 3.0] {
        let factor = Polynomial::new(&x, vec![(1.0, 1), (a, 0)]);
        let expanded = &factor * &factor;
        println!("  (x + {a})² = {expanded}");
    }
    println!();

    // Difference of squares: (a+b)(a-b) = a² - b²
    println!("--- Difference of Squares: (x + a)(x - a) = x² - a² ---\n");
    for a in [1.0, 2.0, 5.0] {
        let plus = Polynomial::new(&x, vec![(1.0, 1), (a, 0)]);
        let minus = Polynomial::new(&x, vec![(1.0, 1), (-a, 0)]);
        let product = &plus * &minus;
        println!("  (x + {a})(x - {a}) = {product}");
    }
    println!();

    // Sum/difference of cubes
    println!("--- Difference of Cubes: (x - 1)(x² + x + 1) = x³ - 1 ---\n");
    let a = Polynomial::new(&x, vec![(1.0, 1), (-1.0, 0)]);
    let b = Polynomial::new(&x, vec![(1.0, 2), (1.0, 1), (1.0, 0)]);
    let product = &a * &b;
    println!("  ({a})({b}) = {product}");
    println!();

    println!("--- Sum of Cubes: (x + 1)(x² - x + 1) = x³ + 1 ---\n");
    let a = Polynomial::new(&x, vec![(1.0, 1), (1.0, 0)]);
    let b = Polynomial::new(&x, vec![(1.0, 2), (-1.0, 1), (1.0, 0)]);
    let product = &a * &b;
    println!("  ({a})({b}) = {product}");
    println!();

    // Pascal's triangle: (x + 1)^n
    println!("--- Pascal's Triangle: Powers of (x + 1) ---\n");
    let base = Polynomial::new(&x, vec![(1.0, 1), (1.0, 0)]);
    let mut current = Polynomial::new(&x, vec![(1.0, 0)]); // 1
    for n in 0..=6 {
        println!("  (x + 1)^{n} = {current}");
        current = &current * &base;
    }
    println!();
}

#[test]
fn demo_area_under_curves() {
    println!("\n{}", "=".repeat(70));
    println!("  DEFINITE INTEGRALS: Area Under Curves");
    println!("{}\n", "=".repeat(70));

    let x = Variable::new("x");

    println!("Computing areas under various polynomial curves:\n");

    let curves: Vec<(&str, Polynomial, f64, f64)> = vec![
        (
            "Constant: f(x) = 3 on [0, 5]  (rectangle)",
            Polynomial::new(&x, vec![(3.0, 0)]),
            0.0,
            5.0,
        ),
        (
            "Linear: f(x) = x on [0, 4]  (triangle)",
            Polynomial::new(&x, vec![(1.0, 1)]),
            0.0,
            4.0,
        ),
        (
            "Quadratic: f(x) = x² on [0, 3]",
            Polynomial::new(&x, vec![(1.0, 2)]),
            0.0,
            3.0,
        ),
        (
            "Parabola: f(x) = -x² + 4 on [-2, 2]  (arch)",
            Polynomial::new(&x, vec![(-1.0, 2), (4.0, 0)]),
            -2.0,
            2.0,
        ),
        (
            "Cubic: f(x) = x³ on [-1, 1]  (symmetric → zero!)",
            Polynomial::new(&x, vec![(1.0, 3)]),
            -1.0,
            1.0,
        ),
    ];

    for (description, poly, a, b) in &curves {
        let area = integ::evaluate_definite(poly, &Bound::Numeric(*a), &Bound::Numeric(*b));
        let antideriv = integ::integrate(poly);
        println!("{description}");
        println!("  f(x)   = {poly}");
        println!("  F(x)   = {antideriv}");
        println!("  F({b}) - F({a}) = {area:.6}");
        println!();
    }

    println!("The integral of x³ on [-1, 1] is zero because x³ is an odd");
    println!("function — the positive area on [0,1] exactly cancels the");
    println!("negative area on [-1,0].\n");
}

#[test]
fn demo_physics_kinematics() {
    println!("\n{}", "=".repeat(70));
    println!("  PHYSICS APPLICATION: Kinematics via Calculus");
    println!("{}\n", "=".repeat(70));

    let t = Variable::new("t");

    // Acceleration: a(t) = -9.8 m/s² (gravity, thrown upward)
    // Initial velocity: v₀ = 20 m/s
    // Initial position: s₀ = 0 m

    println!("A ball is thrown upward at 20 m/s from ground level.");
    println!("Acceleration due to gravity: a(t) = -9.8 m/s²\n");

    // Position: s(t) = -4.9t² + 20t (from integrating twice with initial conditions)
    let position = Polynomial::new(&t, vec![(-4.9, 2), (20.0, 1)]);
    let velocity = diff::differentiate(&position);
    let acceleration = diff::differentiate(&velocity);

    println!("s(t) = {position}  (position, meters)");
    println!("v(t) = {velocity}  (velocity, m/s)");
    println!("a(t) = {acceleration}  (acceleration, m/s²)");
    println!();

    println!("  Time(s)   Position(m)   Velocity(m/s)   Acceleration");
    println!("  ───────   ───────────   ─────────────   ────────────");

    let times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0];
    for time in &times {
        let s = position.evaluate(*time);
        let v = velocity.evaluate(*time);
        let a = acceleration.evaluate(*time);
        let marker = if v.abs() < 0.5 { "  ← peak!" } else { "" };
        println!(
            "  {:>5.1}     {:>9.2}     {:>11.2}     {:>10.1}{marker}",
            time, s, v, a
        );
    }

    // Time to reach peak: v(t) = 0 → -9.8t + 20 = 0 → t = 20/9.8
    let t_peak = 20.0 / 9.8;
    let max_height = position.evaluate(t_peak);
    println!();
    println!("Peak time:   t = {t_peak:.4} s");
    println!("Max height:  s({t_peak:.4}) = {max_height:.4} m");

    // Time to hit ground: s(t) = 0 → -4.9t² + 20t = 0 → t(20 - 4.9t) = 0
    let t_ground = 20.0 / 4.9;
    println!("Hits ground: t = {t_ground:.4} s");
    println!();

    // Verify: ∫₀ᵗ v(t) dt should equal s(t) - s(0)
    println!("Verification: ∫₀ᵗ v(t) dt = s(t) - s(0)");
    for time in &[1.0, 2.0, t_peak] {
        let integral =
            integ::evaluate_definite(&velocity, &Bound::Numeric(0.0), &Bound::Numeric(*time));
        let displacement = position.evaluate(*time) - position.evaluate(0.0);
        let match_str = if (integral - displacement).abs() < 1e-8 {
            "✓"
        } else {
            "✗"
        };
        println!("  t = {time:.4}: ∫v dt = {integral:.4}, s(t) = {displacement:.4}  {match_str}");
    }
    println!();
}
