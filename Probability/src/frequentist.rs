//! Frequentist hypothesis-testing toolkit.
//!
//! Provides the core tools of null-hypothesis significance testing:
//! z-tests, chi-squared tests, and confidence intervals.
//!
//! IMPORTANT CAVEAT (repeated deliberately):
//! A small p-value tells you the observed data would be unlikely
//! *if* the null hypothesis were true. It does NOT tell you the
//! probability that the null hypothesis is false, nor the probability
//! that your alternative hypothesis is true. Confusing these is the
//! single most common error in applied statistics.
//!
//! # Rust Concepts
//!
//! - **`std::f64::consts`**: using π and e
//! - **Tuple return types**: `(z_score, p_value)` for test results
//! - **Structs for results**: `ChiSquaredResult`, `ConfidenceInterval`
//! - **`Display` trait**: formatted output for results

use std::fmt;

// ---------------------------------------------------------------------------
// Normal CDF approximation (Abramowitz & Stegun 26.2.17)
//
// Maximum absolute error: 1.5 × 10⁻⁷
// ---------------------------------------------------------------------------

/// Approximate the standard normal CDF Φ(z) using the
/// Abramowitz & Stegun 26.2.17 rational approximation.
///
/// Returns P(Z ≤ z) for Z ~ N(0,1).
pub fn phi_approx(z: f64) -> f64 {
    let p = 0.2316419_f64;
    let b1 = 0.319381530_f64;
    let b2 = -0.356563782_f64;
    let b3 = 1.781477937_f64;
    let b4 = -1.821255978_f64;
    let b5 = 1.330274429_f64;

    let az = z.abs();
    let t = 1.0 / (1.0 + p * az);
    let pdf = (-0.5 * az * az).exp() / (2.0 * std::f64::consts::PI).sqrt();

    let cdf =
        1.0 - pdf * (b1 * t + b2 * t.powi(2) + b3 * t.powi(3) + b4 * t.powi(4) + b5 * t.powi(5));

    if z >= 0.0 {
        cdf
    } else {
        1.0 - cdf
    }
}

// ---------------------------------------------------------------------------
// Chi-squared CDF via the regularized incomplete gamma function
// ---------------------------------------------------------------------------

// Lanczos approximation for ln(Γ(x)), for x > 0.
fn ln_gamma(x: f64) -> f64 {
    const COEFFICIENTS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];

    let x = x - 1.0;
    let mut series = COEFFICIENTS[0];
    for (i, coefficient) in COEFFICIENTS.iter().enumerate().skip(1) {
        series += coefficient / (x + i as f64);
    }
    let t = x + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + series.ln()
}

fn gamma_p_series(a: f64, x: f64) -> f64 {
    let mut a_plus_n = a;
    let mut sum = 1.0 / a;
    let mut term = sum;
    for _ in 0..1000 {
        a_plus_n += 1.0;
        term *= x / a_plus_n;
        sum += term;
        if term.abs() <= sum.abs() * 1e-15 {
            break;
        }
    }
    (sum * (-x + a * x.ln() - ln_gamma(a)).exp()).clamp(0.0, 1.0)
}

fn gamma_q_continued_fraction(a: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    const EPSILON: f64 = 1e-15;

    let mut b = x + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..1000 {
        let i = i as f64;
        let coefficient = -i * (i - a);
        b += 2.0;
        d = coefficient * d + b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + coefficient / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < EPSILON {
            break;
        }
    }
    ((-x + a * x.ln() - ln_gamma(a)).exp() * h).clamp(0.0, 1.0)
}

fn regularized_gamma_p(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        0.0
    } else if x.is_infinite() {
        1.0
    } else if x < a + 1.0 {
        gamma_p_series(a, x)
    } else {
        1.0 - gamma_q_continued_fraction(a, x)
    }
}

fn regularized_gamma_q(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        1.0
    } else if x.is_infinite() {
        0.0
    } else if x < a + 1.0 {
        1.0 - gamma_p_series(a, x)
    } else {
        gamma_q_continued_fraction(a, x)
    }
}

/// Chi-squared CDF P(X ≤ x) with `df` degrees of freedom.
pub fn chi_squared_cdf(x: f64, df: usize) -> f64 {
    assert!(df > 0, "degrees of freedom must be positive");
    regularized_gamma_p(df as f64 / 2.0, x / 2.0)
}

/// Upper chi-squared tail probability P(X > x) with `df` degrees of freedom.
///
/// This is the survival function used for p-values. Computing the upper tail
/// directly avoids the cancellation that `1.0 - chi_squared_cdf(x, df)`
/// suffers when the p-value is very small.
pub fn chi_squared_sf(x: f64, df: usize) -> f64 {
    assert!(df > 0, "degrees of freedom must be positive");
    regularized_gamma_q(df as f64 / 2.0, x / 2.0)
}

// ---------------------------------------------------------------------------
// Z-score
// ---------------------------------------------------------------------------

/// Compute the standard z-score: (observed − expected) / std_dev.
///
/// # Panics
///
/// Panics if `std_dev` is not positive.
pub fn z_score(observed: f64, expected: f64, std_dev: f64) -> f64 {
    assert!(std_dev > 0.0, "std_dev must be positive");
    (observed - expected) / std_dev
}

// ---------------------------------------------------------------------------
// One-sample z-test for a proportion
// ---------------------------------------------------------------------------

/// Result of a z-test.
#[derive(Debug, Clone, Copy)]
pub struct ZTestResult {
    /// The z-score statistic.
    pub z: f64,
    /// Two-tailed p-value.
    pub p_value: f64,
}

impl fmt::Display for ZTestResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "z = {:.4}, p-value = {:.6e}", self.z, self.p_value)
    }
}

/// One-sample z-test for a binomial proportion.
///
/// Tests H₀: p = `hypothesised_p` against H₁: p ≠ `hypothesised_p` (two-tailed).
///
/// # Example
///
/// ```rust
/// use probability::frequentist::z_test_proportion;
///
/// // 52 heads out of 100 flips — is the coin fair?
/// let result = z_test_proportion(52, 100, 0.5);
/// assert!(result.p_value > 0.05); // not significant
/// ```
pub fn z_test_proportion(successes: usize, n: usize, hypothesised_p: f64) -> ZTestResult {
    assert!(n > 0, "sample size must be positive");
    assert!(
        successes <= n,
        "successes ({successes}) cannot exceed n ({n})"
    );
    assert!(
        hypothesised_p > 0.0 && hypothesised_p < 1.0,
        "hypothesised_p must be in (0, 1)"
    );
    let p0 = hypothesised_p;
    let nf = n as f64;
    let p_hat = successes as f64 / nf;
    let se = (p0 * (1.0 - p0) / nf).sqrt();
    let z = (p_hat - p0) / se;
    let p_value = (2.0 * (1.0 - phi_approx(z.abs()))).min(1.0);
    ZTestResult { z, p_value }
}

// ---------------------------------------------------------------------------
// Pearson's chi-squared test (goodness-of-fit)
// ---------------------------------------------------------------------------

/// Result of a chi-squared test.
#[derive(Debug, Clone, Copy)]
pub struct ChiSquaredResult {
    /// The chi-squared statistic.
    pub chi_squared: f64,
    /// Degrees of freedom.
    pub df: usize,
    /// P-value.
    pub p_value: f64,
}

impl fmt::Display for ChiSquaredResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "χ² = {:.4}, df = {}, p-value = {:.6e}",
            self.chi_squared, self.df, self.p_value
        )
    }
}

/// Pearson's chi-squared goodness-of-fit test.
///
/// `observed` and `expected` must be equal-length slices of counts.
///
/// H₀: observed counts follow the expected distribution.
///
/// # Example
///
/// ```rust
/// use probability::frequentist::chi_squared_test;
///
/// // A die rolled 60 times — is it fair?
/// let observed = vec![8.0, 12.0, 10.0, 9.0, 11.0, 10.0];
/// let expected = vec![10.0; 6];
/// let result = chi_squared_test(&observed, &expected);
/// assert!(result.p_value > 0.05); // looks fair
/// ```
pub fn chi_squared_test(observed: &[f64], expected: &[f64]) -> ChiSquaredResult {
    assert_eq!(
        observed.len(),
        expected.len(),
        "observed and expected must have the same length"
    );
    assert!(
        observed.len() >= 2,
        "need at least 2 categories, got {}",
        observed.len()
    );
    assert!(
        observed.iter().all(|o| o.is_finite() && *o >= 0.0),
        "observed counts must be finite and non-negative"
    );
    assert!(
        expected.iter().all(|e| e.is_finite() && *e > 0.0),
        "expected counts must be finite and positive"
    );
    let observed_total: f64 = observed.iter().sum();
    let expected_total: f64 = expected.iter().sum();
    assert!(
        (observed_total - expected_total).abs() <= 1e-9 * expected_total.max(1.0),
        "observed and expected totals must match (got {observed_total} and {expected_total})"
    );

    let chi2: f64 = observed
        .iter()
        .zip(expected.iter())
        .map(|(o, e)| (o - e).powi(2) / e)
        .sum();

    let df = observed.len() - 1;
    let p_value = chi_squared_sf(chi2, df);

    ChiSquaredResult {
        chi_squared: chi2,
        df,
        p_value,
    }
}

/// Pearson's chi-squared test of independence for an r-by-c contingency table.
///
/// Rows and columns must each contain at least two categories. The expected
/// counts are calculated from the row and column totals, and the degrees of
/// freedom are `(rows - 1) * (columns - 1)`.
///
/// # Panics
///
/// Panics if the table has fewer than two rows or columns, if rows have
/// different lengths, if any cell is negative or non-finite, or if a row or
/// column has a zero total.
///
/// # Example
///
/// ```rust
/// use probability::frequentist::chi_squared_independence_test;
///
/// let table = [[10.0, 20.0], [30.0, 40.0]];
/// let result = chi_squared_independence_test(&table);
/// assert_eq!(result.df, 1);
/// ```
pub fn chi_squared_independence_test<R: AsRef<[f64]>>(rows_input: &[R]) -> ChiSquaredResult {
    let table: Vec<&[f64]> = rows_input.iter().map(AsRef::as_ref).collect();
    let rows = table.len();
    assert!(rows >= 2, "a contingency table needs at least 2 rows");
    let columns = table[0].len();
    assert!(columns >= 2, "a contingency table needs at least 2 columns");
    assert!(
        table.iter().all(|row| row.len() == columns),
        "all contingency-table rows must have the same length"
    );
    assert!(
        table
            .iter()
            .flat_map(|row| row.iter())
            .all(|cell| cell.is_finite() && *cell >= 0.0),
        "contingency-table cells must be finite and non-negative"
    );

    let row_totals: Vec<f64> = table.iter().map(|row| row.iter().sum()).collect();
    let column_totals: Vec<f64> = (0..columns)
        .map(|column| table.iter().map(|row| row[column]).sum())
        .collect();
    let total: f64 = row_totals.iter().sum();
    assert!(
        total > 0.0,
        "the contingency table must contain some counts"
    );
    assert!(
        row_totals.iter().all(|total| *total > 0.0)
            && column_totals.iter().all(|total| *total > 0.0),
        "every contingency-table row and column must contain a positive total"
    );

    let mut chi2 = 0.0;
    for row in 0..rows {
        for column in 0..columns {
            let expected = row_totals[row] * column_totals[column] / total;
            chi2 += (table[row][column] - expected).powi(2) / expected;
        }
    }
    let df = (rows - 1) * (columns - 1);

    ChiSquaredResult {
        chi_squared: chi2,
        df,
        p_value: chi_squared_sf(chi2, df),
    }
}

// ---------------------------------------------------------------------------
// Wilson score confidence interval for a proportion
// ---------------------------------------------------------------------------

/// A confidence interval with lower and upper bounds.
#[derive(Debug, Clone, Copy)]
pub struct ConfidenceInterval {
    /// Lower bound of the interval.
    pub lower: f64,
    /// Upper bound of the interval.
    pub upper: f64,
    /// Confidence level (e.g. 0.95).
    pub confidence: f64,
}

impl fmt::Display for ConfidenceInterval {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:.0}% CI: [{:.4}, {:.4}]  ({:.2}% – {:.2}%)",
            self.confidence * 100.0,
            self.lower,
            self.upper,
            self.lower * 100.0,
            self.upper * 100.0,
        )
    }
}

/// Return the z* critical value for a two-sided confidence level.
///
/// Uses a lookup table for common values and bisection fallback.
fn z_critical(confidence: f64) -> f64 {
    // Common values hard-coded for accuracy.
    let table = [(0.90, 1.6449), (0.95, 1.9600), (0.99, 2.5758)];

    for &(c, z) in &table {
        if (confidence - c).abs() < 1e-6 {
            return z;
        }
    }

    // Fallback: solve Φ(z) = (1+confidence)/2 by bisection.
    let target = (1.0 + confidence) / 2.0;
    let mut lo = 0.0_f64;
    let mut hi = 5.0_f64;
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        if phi_approx(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) / 2.0
}

/// Wilson score confidence interval for a binomial proportion.
///
/// More accurate than the Wald (normal-approximation) interval,
/// especially for small samples or extreme proportions.
///
/// # Example
///
/// ```rust
/// use probability::frequentist::confidence_interval_proportion;
///
/// // 30 successes out of 100 trials
/// let ci = confidence_interval_proportion(30, 100, 0.95);
/// assert!(ci.lower < 0.30 && ci.upper > 0.30);
/// ```
pub fn confidence_interval_proportion(
    successes: usize,
    n: usize,
    confidence: f64,
) -> ConfidenceInterval {
    assert!(n > 0, "sample size must be positive");
    assert!(
        successes <= n,
        "successes ({successes}) cannot exceed n ({n})"
    );
    assert!(
        confidence > 0.0 && confidence < 1.0,
        "confidence must be in (0, 1)"
    );
    let nf = n as f64;
    let p = successes as f64 / nf;
    let z = z_critical(confidence);
    let z2 = z * z;
    let denom = 1.0 + z2 / nf;
    let centre = (p + z2 / (2.0 * nf)) / denom;
    let margin = (z * (p * (1.0 - p) / nf + z2 / (4.0 * nf * nf)).sqrt()) / denom;

    ConfidenceInterval {
        lower: (centre - margin).max(0.0),
        upper: (centre + margin).min(1.0),
        confidence,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_phi_approx_symmetry() {
        assert!((phi_approx(0.0) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_phi_approx_known_values() {
        // Φ(1.96) ≈ 0.975
        assert!((phi_approx(1.96) - 0.975).abs() < 0.001);
        // Φ(-1.96) ≈ 0.025
        assert!((phi_approx(-1.96) - 0.025).abs() < 0.001);
        // Φ(2.576) ≈ 0.995
        assert!((phi_approx(2.576) - 0.995).abs() < 0.001);
    }

    #[test]
    fn test_z_score() {
        let z = z_score(105.0, 100.0, 10.0);
        assert!((z - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_z_test_fair_coin() {
        // 52 heads in 100 flips — not significant
        let result = z_test_proportion(52, 100, 0.5);
        assert!(result.p_value > 0.05);
    }

    #[test]
    fn test_z_test_biased_coin() {
        // 80 heads in 100 flips — highly significant
        let result = z_test_proportion(80, 100, 0.5);
        assert!(result.p_value < 0.001);
    }

    #[test]
    fn test_chi_squared_fair_die() {
        let observed = vec![8.0, 12.0, 10.0, 9.0, 11.0, 10.0];
        let expected = vec![10.0; 6];
        let result = chi_squared_test(&observed, &expected);
        assert!(result.p_value > 0.05);
        assert_eq!(result.df, 5);
    }

    #[test]
    fn test_chi_squared_loaded_die() {
        // Dramatically different from expected
        let observed = vec![5.0, 5.0, 5.0, 5.0, 5.0, 35.0];
        let expected = vec![10.0; 6];
        let result = chi_squared_test(&observed, &expected);
        assert!(result.p_value < 0.01);
    }

    #[test]
    fn test_confidence_interval() {
        let ci = confidence_interval_proportion(30, 100, 0.95);
        assert!(ci.lower < 0.30);
        assert!(ci.upper > 0.30);
        assert!(ci.lower > 0.0);
        assert!(ci.upper < 1.0);
    }

    #[test]
    fn test_z_critical_known() {
        assert!((z_critical(0.95) - 1.96).abs() < 0.001);
        assert!((z_critical(0.99) - 2.5758).abs() < 0.001);
    }

    #[test]
    #[should_panic]
    fn test_chi_squared_single_category_rejected() {
        chi_squared_test(&[10.0], &[10.0]);
    }

    #[test]
    #[should_panic]
    fn test_z_test_empty_sample_rejected() {
        z_test_proportion(0, 0, 0.5);
    }

    #[test]
    fn test_chi_squared_cdf() {
        // The 0.95 quantile of χ² with df=1 is about 3.841458820694.
        let cdf = chi_squared_cdf(3.841_458_820_694, 1);
        assert!((cdf - 0.95).abs() < 1e-9);
        assert!((cdf + chi_squared_sf(3.841_458_820_694, 1) - 1.0).abs() < 1e-12);

        let fair = chi_squared_sf(0.8, 5);
        assert!((fair - 0.977_033_343_756_926).abs() < 1e-12);
        let loaded = chi_squared_sf(80.6, 5);
        assert!((loaded - 6.285_154_914_798_17e-16).abs() / loaded < 1e-9);
    }

    #[test]
    fn test_chi_squared_independence_2x2() {
        let table = [[10.0, 20.0], [30.0, 40.0]];
        let result = chi_squared_independence_test(&table);
        assert_eq!(result.df, 1);
        assert!(result.p_value > 0.05);
    }

    #[test]
    #[should_panic(expected = "positive total")]
    fn test_chi_squared_independence_zero_margin_rejected() {
        let table = [[0.0, 0.0], [10.0, 20.0]];
        chi_squared_independence_test(&table);
    }

    #[test]
    #[should_panic]
    fn test_chi_squared_zero_expected_rejected() {
        chi_squared_test(&[1.0, 1.0], &[0.0, 2.0]);
    }

    #[test]
    #[should_panic]
    fn test_chi_squared_mismatched_totals_rejected() {
        chi_squared_test(&[10.0, 10.0], &[10.0, 20.0]);
    }
}
