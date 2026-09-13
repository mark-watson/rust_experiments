//! Correlation helpers.
//!
//! NOTE: Correlation measures *association*, NOT causation.
//! A high |r| between X and Y does not imply that X causes Y,
//! that Y causes X, or even that they share a direct mechanism.
//! Confounders, selection bias, and reverse causation are always
//! possible. Use these statistics as descriptive summaries, not
//! as evidence of causal relationships.
//!
//! # Rust Concepts
//!
//! - **Iterator adaptors**: `zip`, `map`, `fold`, `enumerate`
//! - **`PartialOrd` on `f64`**: careful sorting with NaN handling
//! - **Slices and generics**: functions accept `&[f64]`

use std::fmt;

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Errors from correlation computations.
#[derive(Debug)]
pub enum CorrelationError {
    /// The two input vectors have different lengths.
    LengthMismatch { len_x: usize, len_y: usize },
    /// Input is too short (need at least 2 elements).
    TooFewElements(usize),
}

impl fmt::Display for CorrelationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CorrelationError::LengthMismatch { len_x, len_y } => {
                write!(
                    f,
                    "Length mismatch: xs has {len_x} elements, ys has {len_y}"
                )
            }
            CorrelationError::TooFewElements(n) => {
                write!(f, "Need at least 2 elements, got {n}")
            }
        }
    }
}

impl std::error::Error for CorrelationError {}

// ---------------------------------------------------------------------------
// Basic statistics
// ---------------------------------------------------------------------------

/// Arithmetic mean of a slice.
///
/// # Panics
///
/// Panics on an empty slice.
pub fn mean(xs: &[f64]) -> f64 {
    assert!(!xs.is_empty(), "mean of empty slice is undefined");
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// Population standard deviation of a slice.
///
/// # Panics
///
/// Panics on an empty slice.
pub fn std_dev(xs: &[f64]) -> f64 {
    assert!(!xs.is_empty(), "std_dev of empty slice is undefined");
    let m = mean(xs);
    let variance = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / xs.len() as f64;
    variance.sqrt()
}

// ---------------------------------------------------------------------------
// Ranking (for Spearman)
// ---------------------------------------------------------------------------

/// Compute ranks (1-based, average for ties) for a slice of values.
///
/// # Rust Concept: Sorting f64
///
/// `f64` only implements `PartialOrd` (because of NaN), so we use
/// `partial_cmp` with a fallback.
fn rank_list(xs: &[f64]) -> Vec<f64> {
    let n = xs.len();

    // Create (value, original_index) pairs and sort by value.
    let mut indexed: Vec<(f64, usize)> = xs
        .iter()
        .copied()
        .enumerate()
        .map(|(i, x)| (x, i))
        .collect();
    indexed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        // Find the end of the tie group.
        let mut j = i;
        while j < n && indexed[j].0 == indexed[i].0 {
            j += 1;
        }
        // Average rank for this group (1-based).
        let avg_rank = (i + 1 + j) as f64 / 2.0;
        for k in i..j {
            ranks[indexed[k].1] = avg_rank;
        }
        i = j;
    }

    ranks
}

// ---------------------------------------------------------------------------
// Pearson r
// ---------------------------------------------------------------------------

/// Pearson product-moment correlation coefficient.
///
/// `xs` and `ys` must be equal-length slices.
///
/// WARNING: measures linear association only — not causation.
///
/// # Example
///
/// ```rust
/// use probability::correlation::pearson_r;
///
/// let xs = vec![1.0, 2.0, 3.0, 4.0, 5.0];
/// let ys = vec![2.0, 4.0, 6.0, 8.0, 10.0];
/// let r = pearson_r(&xs, &ys).unwrap();
/// assert!((r - 1.0).abs() < 1e-10); // perfect positive correlation
/// ```
pub fn pearson_r(xs: &[f64], ys: &[f64]) -> Result<f64, CorrelationError> {
    if xs.len() != ys.len() {
        return Err(CorrelationError::LengthMismatch {
            len_x: xs.len(),
            len_y: ys.len(),
        });
    }
    if xs.len() < 2 {
        return Err(CorrelationError::TooFewElements(xs.len()));
    }

    let n = xs.len() as f64;
    let mx = mean(xs);
    let my = mean(ys);
    let sx = std_dev(xs);
    let sy = std_dev(ys);

    if sx == 0.0 || sy == 0.0 {
        return Ok(0.0); // constant variable → no correlation
    }

    let covariance: f64 = xs
        .iter()
        .zip(ys.iter())
        .map(|(x, y)| (x - mx) * (y - my))
        .sum();

    Ok(covariance / (n * sx * sy))
}

// ---------------------------------------------------------------------------
// Spearman ρ
// ---------------------------------------------------------------------------

/// Spearman rank-order correlation coefficient.
///
/// Converts `xs` and `ys` to ranks, then computes Pearson r on those ranks.
///
/// WARNING: measures monotonic association only — not causation.
///
/// # Example
///
/// ```rust
/// use probability::correlation::spearman_rho;
///
/// let xs = vec![1.0, 2.0, 3.0, 4.0, 5.0];
/// let ys = vec![5.0, 6.0, 7.0, 8.0, 100.0]; // monotonic but not linear
/// let rho = spearman_rho(&xs, &ys).unwrap();
/// assert!((rho - 1.0).abs() < 1e-10); // perfect monotonic correlation
/// ```
pub fn spearman_rho(xs: &[f64], ys: &[f64]) -> Result<f64, CorrelationError> {
    if xs.len() != ys.len() {
        return Err(CorrelationError::LengthMismatch {
            len_x: xs.len(),
            len_y: ys.len(),
        });
    }
    let rx = rank_list(xs);
    let ry = rank_list(ys);
    pearson_r(&rx, &ry)
}

// ---------------------------------------------------------------------------
// Correlation matrix
// ---------------------------------------------------------------------------

/// An entry in a correlation matrix: (name_a, name_b, pearson_r).
#[derive(Debug, Clone)]
pub struct CorrelationEntry {
    pub name_a: String,
    pub name_b: String,
    pub r: f64,
}

impl fmt::Display for CorrelationEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "  r({}, {}) = {:.4}", self.name_a, self.name_b, self.r)
    }
}

/// Compute a correlation matrix for a set of named variables.
///
/// `data` is a slice of `(name, values)` pairs. Returns all pairwise
/// Pearson r correlations.
///
/// # Example
///
/// ```rust
/// use probability::correlation::correlation_matrix;
///
/// let data = vec![
///     ("height", vec![170.0, 175.0, 180.0, 185.0]),
///     ("weight", vec![65.0, 70.0, 80.0, 85.0]),
/// ];
/// let matrix = correlation_matrix(&data).unwrap();
/// assert_eq!(matrix.len(), 4); // 2×2 matrix
/// ```
pub fn correlation_matrix(
    data: &[(&str, Vec<f64>)],
) -> Result<Vec<CorrelationEntry>, CorrelationError> {
    let mut entries = Vec::new();
    for (name_a, vals_a) in data {
        for (name_b, vals_b) in data {
            let r = pearson_r(vals_a, vals_b)?;
            entries.push(CorrelationEntry {
                name_a: name_a.to_string(),
                name_b: name_b.to_string(),
                r,
            });
        }
    }
    Ok(entries)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mean() {
        assert!((mean(&[1.0, 2.0, 3.0, 4.0, 5.0]) - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_std_dev() {
        let sd = std_dev(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
        assert!((sd - 2.0).abs() < 0.01);
    }

    #[test]
    fn test_rank_list_no_ties() {
        let ranks = rank_list(&[30.0, 10.0, 20.0]);
        assert_eq!(ranks, vec![3.0, 1.0, 2.0]);
    }

    #[test]
    fn test_rank_list_with_ties() {
        let ranks = rank_list(&[10.0, 20.0, 20.0, 30.0]);
        // 20.0 appears at positions 2 and 3 → average rank = 2.5
        assert_eq!(ranks, vec![1.0, 2.5, 2.5, 4.0]);
    }

    #[test]
    fn test_pearson_perfect_positive() {
        let xs = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let ys = vec![2.0, 4.0, 6.0, 8.0, 10.0];
        let r = pearson_r(&xs, &ys).unwrap();
        assert!((r - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_pearson_perfect_negative() {
        let xs = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let ys = vec![10.0, 8.0, 6.0, 4.0, 2.0];
        let r = pearson_r(&xs, &ys).unwrap();
        assert!((r - (-1.0)).abs() < 1e-10);
    }

    #[test]
    fn test_pearson_no_correlation() {
        // x² pattern — zero linear correlation
        let xs = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
        let ys = vec![4.0, 1.0, 0.0, 1.0, 4.0];
        let r = pearson_r(&xs, &ys).unwrap();
        assert!(r.abs() < 1e-10);
    }

    #[test]
    fn test_pearson_constant_variable() {
        let xs = vec![1.0, 1.0, 1.0];
        let ys = vec![1.0, 2.0, 3.0];
        let r = pearson_r(&xs, &ys).unwrap();
        assert_eq!(r, 0.0);
    }

    #[test]
    #[should_panic]
    fn test_mean_empty_rejected() {
        mean(&[]);
    }

    #[test]
    fn test_pearson_too_few_elements() {
        assert!(pearson_r(&[1.0], &[2.0]).is_err());
    }

    #[test]
    fn test_pearson_length_mismatch() {
        assert!(pearson_r(&[1.0, 2.0], &[1.0]).is_err());
    }

    #[test]
    fn test_spearman_perfect_monotonic() {
        let xs = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let ys = vec![5.0, 6.0, 7.0, 8.0, 100.0]; // monotonic but not linear
        let rho = spearman_rho(&xs, &ys).unwrap();
        assert!((rho - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_correlation_matrix() {
        let data = vec![("a", vec![1.0, 2.0, 3.0]), ("b", vec![2.0, 4.0, 6.0])];
        let matrix = correlation_matrix(&data).unwrap();
        assert_eq!(matrix.len(), 4); // 2×2
                                     // Diagonal should be 1.0
        let aa = matrix
            .iter()
            .find(|e| e.name_a == "a" && e.name_b == "a")
            .unwrap();
        assert!((aa.r - 1.0).abs() < 1e-10);
    }
}
