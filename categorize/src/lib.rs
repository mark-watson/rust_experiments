//! # categorize
//!
//! Text categorization and extractive summarization, ported from Common Lisp
//! `categorize_summarize`.
//!
//! ## Rust Concepts Covered
//!
//! - **Enums & structs**: `CategoryScore`, `SentenceScore`, `Category`
//! - **`sort_by`**: Sorting with closures and `f64::total_cmp`
//! - **`Vec::retain`**: In-place filtering
//! - **`HashMap<String, f64>`**: Keyword weight maps
//! - **Iterator combinators**: `.filter()`, `.map()`, `.collect()`
//! - **Closures**: Used throughout for scoring and filtering
//!
//! ## Example
//!
//! ```rust
//! use categorize::{categorize, default_categories};
//!
//! let text = "The stock market crashed and the economy is in recession";
//! let words: Vec<String> = text.split_whitespace().map(String::from).collect();
//! let cats = default_categories();
//! let scores = categorize(&words, &cats);
//! assert!(scores[0].name == "economy");
//! ```

use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// A topic category with associated keyword weights.
#[derive(Debug, Clone)]
pub struct Category {
    pub name: String,
    pub keywords: HashMap<String, f64>,
}

/// A category score result.
#[derive(Debug, Clone)]
pub struct CategoryScore {
    pub name: String,
    pub score: f64,
}

/// A scored sentence for summarization.
#[derive(Debug, Clone)]
pub struct SentenceScore {
    pub text: String,
    pub score: f64,
}

// ---------------------------------------------------------------------------
// Default categories (inline data — no external files)
// ---------------------------------------------------------------------------

/// Return the built-in set of topic categories with keyword weights.
///
/// Derived from the CL `categorize_summarize` data tables.
pub fn default_categories() -> Vec<Category> {
    vec![
        Category {
            name: "economy".into(),
            keywords: HashMap::from([
                ("debt".into(), 3826.0),
                ("money".into(), 1809.0),
                ("business".into(), 1631.0),
                ("tax".into(), 1572.0),
                ("poverty".into(), 1512.0),
                ("economy".into(), 1097.0),
                ("corporate".into(), 1038.0),
                ("credit".into(), 889.0),
                ("budget".into(), 889.0),
                ("government".into(), 889.0),
                ("spending".into(), 800.0),
                ("consumer".into(), 800.0),
                ("prices".into(), 711.0),
                ("financial".into(), 652.0),
                ("economic".into(), 622.0),
                ("jobs".into(), 622.0),
                ("income".into(), 593.0),
                ("price".into(), 563.0),
                ("interest".into(), 563.0),
                ("rate".into(), 533.0),
                ("market".into(), 533.0),
                ("stock".into(), 504.0),
                ("taxes".into(), 504.0),
                ("markets".into(), 474.0),
                ("insurance".into(), 474.0),
                ("company".into(), 474.0),
                ("gdp".into(), 415.0),
                ("mortgage".into(), 504.0),
            ]),
        },
        Category {
            name: "health".into(),
            keywords: HashMap::from([
                ("health".into(), 3500.0),
                ("medical".into(), 2800.0),
                ("disease".into(), 2400.0),
                ("patients".into(), 2200.0),
                ("treatment".into(), 2000.0),
                ("hospital".into(), 1800.0),
                ("doctor".into(), 1600.0),
                ("clinical".into(), 1400.0),
                ("drug".into(), 1200.0),
                ("cancer".into(), 1100.0),
                ("symptoms".into(), 1000.0),
                ("diagnosis".into(), 950.0),
                ("therapy".into(), 900.0),
                ("surgery".into(), 850.0),
                ("vaccine".into(), 800.0),
                ("infection".into(), 750.0),
                ("medicine".into(), 700.0),
                ("pharmaceutical".into(), 650.0),
                ("nurse".into(), 600.0),
                ("wellness".into(), 550.0),
            ]),
        },
        Category {
            name: "politics".into(),
            keywords: HashMap::from([
                ("president".into(), 3200.0),
                ("congress".into(), 2800.0),
                ("election".into(), 2600.0),
                ("vote".into(), 2400.0),
                ("democrat".into(), 2200.0),
                ("republican".into(), 2200.0),
                ("senator".into(), 2000.0),
                ("political".into(), 1800.0),
                ("campaign".into(), 1600.0),
                ("legislation".into(), 1400.0),
                ("policy".into(), 1200.0),
                ("governor".into(), 1100.0),
                ("party".into(), 1000.0),
                ("conservative".into(), 950.0),
                ("liberal".into(), 900.0),
                ("reform".into(), 850.0),
                ("bill".into(), 800.0),
                ("amendment".into(), 750.0),
                ("debate".into(), 700.0),
                ("administration".into(), 650.0),
            ]),
        },
        Category {
            name: "technology".into(),
            keywords: HashMap::from([
                ("software".into(), 3200.0),
                ("computer".into(), 2800.0),
                ("internet".into(), 2600.0),
                ("data".into(), 2400.0),
                ("digital".into(), 2200.0),
                ("technology".into(), 2000.0),
                ("algorithm".into(), 1800.0),
                ("programming".into(), 1600.0),
                ("artificial".into(), 1400.0),
                ("intelligence".into(), 1400.0),
                ("machine".into(), 1200.0),
                ("learning".into(), 1200.0),
                ("cloud".into(), 1100.0),
                ("network".into(), 1000.0),
                ("database".into(), 950.0),
                ("security".into(), 900.0),
                ("code".into(), 850.0),
                ("hardware".into(), 800.0),
                ("processor".into(), 750.0),
                ("silicon".into(), 700.0),
            ]),
        },
        Category {
            name: "sports".into(),
            keywords: HashMap::from([
                ("game".into(), 3000.0),
                ("team".into(), 2800.0),
                ("player".into(), 2600.0),
                ("season".into(), 2400.0),
                ("championship".into(), 2200.0),
                ("coach".into(), 2000.0),
                ("score".into(), 1800.0),
                ("league".into(), 1600.0),
                ("football".into(), 1400.0),
                ("basketball".into(), 1400.0),
                ("baseball".into(), 1400.0),
                ("soccer".into(), 1400.0),
                ("win".into(), 1200.0),
                ("match".into(), 1100.0),
                ("tournament".into(), 1000.0),
                ("athlete".into(), 950.0),
                ("stadium".into(), 900.0),
                ("training".into(), 850.0),
                ("record".into(), 800.0),
            ]),
        },
        Category {
            name: "science".into(),
            keywords: HashMap::from([
                ("research".into(), 3200.0),
                ("study".into(), 2800.0),
                ("experiment".into(), 2600.0),
                ("theory".into(), 2400.0),
                ("scientist".into(), 2200.0),
                ("discovery".into(), 2000.0),
                ("physics".into(), 1800.0),
                ("chemistry".into(), 1600.0),
                ("biology".into(), 1400.0),
                ("evolution".into(), 1200.0),
                ("quantum".into(), 1100.0),
                ("atom".into(), 1000.0),
                ("molecule".into(), 950.0),
                ("genome".into(), 900.0),
                ("hypothesis".into(), 850.0),
                ("laboratory".into(), 800.0),
                ("observation".into(), 750.0),
                ("evidence".into(), 700.0),
                ("species".into(), 650.0),
                ("climate".into(), 600.0),
            ]),
        },
    ]
}

// ---------------------------------------------------------------------------
// Categorization
// ---------------------------------------------------------------------------

/// Categorize a list of words by scoring them against keyword categories.
///
/// Returns categories sorted by score (highest first), filtering out
/// categories below half the top score.
///
/// # Rust Concept: `sort_by` with closures
///
/// `Vec::sort_by` takes a closure that compares two elements. For `f64`,
/// we use `f64::total_cmp` which handles NaN correctly.
///
/// # Examples
///
/// ```
/// use categorize::{categorize, default_categories};
///
/// let words: Vec<String> = "The economy is growing and stock prices are up"
///     .split_whitespace().map(String::from).collect();
/// let cats = default_categories();
/// let scores = categorize(&words, &cats);
/// assert!(!scores.is_empty());
/// assert_eq!(scores[0].name, "economy");
/// ```
pub fn categorize(words: &[String], categories: &[Category]) -> Vec<CategoryScore> {
    // Lowercase once up front instead of once per category.
    let lowered: Vec<String> = words.iter().map(|w| w.to_lowercase()).collect();
    let mut scores: Vec<CategoryScore> = categories
        .iter()
        .filter_map(|cat| {
            let total: f64 = lowered.iter().filter_map(|lw| cat.keywords.get(lw)).sum();

            if total > 0.01 {
                Some(CategoryScore {
                    name: cat.name.clone(),
                    score: (total * 10.0).round() / 10.0,
                })
            } else {
                None
            }
        })
        .collect();

    // Sort descending by score
    scores.sort_by(|a, b| b.score.total_cmp(&a.score));

    // Filter: keep only scores above half the top score
    if let Some(top) = scores.first() {
        let cutoff = top.score / 2.0;
        scores.retain(|s| s.score >= cutoff);
    }

    scores
}

// ---------------------------------------------------------------------------
// Summarization
// ---------------------------------------------------------------------------

/// Perform extractive summarization by scoring sentences based on
/// how many category-relevant words they contain.
///
/// Returns the top sentences (up to 3) joined into a summary string.
///
/// # Rust Concept: `Vec::retain` and `sort_by`
///
/// `retain` filters a `Vec` in-place, keeping only elements matching
/// the predicate. Combined with `sort_by`, this provides efficient
/// filtering and ordering.
pub fn summarize(
    words: &[String],
    categories: &[CategoryScore],
    all_categories: &[Category],
) -> String {
    // Build combined keyword weight map from matched categories
    let by_name: HashMap<&str, &Category> = all_categories
        .iter()
        .map(|cat| (cat.name.as_str(), cat))
        .collect();
    let mut weight_map: HashMap<String, f64> = HashMap::new();
    for cs in categories {
        if let Some(cat) = by_name.get(cs.name.as_str()) {
            for (word, weight) in &cat.keywords {
                *weight_map.entry(word.clone()).or_default() += weight * cs.score * 0.01;
            }
        }
    }

    // Split words into sentences and score each
    let mut sentences: Vec<SentenceScore> = Vec::new();
    let mut current_sentence: Vec<String> = Vec::new();
    let mut score: f64 = 0.0;

    for w in words {
        let lw = w.to_lowercase();
        if let Some(&weight) = weight_map.get(&lw) {
            score += weight;
        }
        current_sentence.push(w.clone());

        if w == "." || w == "!" || w == "?" || w == ";" {
            let len = current_sentence.len();
            if len > 4 && len < 30 {
                let sentence_score = score / (1 + len) as f64;
                if sentence_score > 0.4 {
                    let mut text = current_sentence.join(" ");
                    text = text.replace(" .", ".");
                    text = text.replace(" !", "!");
                    text = text.replace(" ?", "?");
                    text = text.replace(" ;", ";");
                    sentences.push(SentenceScore {
                        text,
                        score: sentence_score,
                    });
                }
            }
            current_sentence.clear();
            score = 0.0;
        }
    }

    // Sort by score descending
    sentences.sort_by(|a, b| b.score.total_cmp(&a.score));

    // Take top sentences (up to 3)
    let max = sentences.len().min(3);
    if max == 0 {
        return "<no summary>".to_string();
    }

    sentences[..max]
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn to_words(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn test_categorize_economy() {
        let words = to_words("The stock market crashed and the economy is in recession");
        let cats = default_categories();
        let scores = categorize(&words, &cats);
        assert!(!scores.is_empty());
        assert_eq!(scores[0].name, "economy");
    }

    #[test]
    fn test_categorize_technology() {
        let words = to_words(
            "The new software algorithm uses machine learning and artificial intelligence",
        );
        let cats = default_categories();
        let scores = categorize(&words, &cats);
        assert!(!scores.is_empty());
        assert_eq!(scores[0].name, "technology");
    }

    #[test]
    fn test_categorize_health() {
        let words = to_words("The patients received treatment at the hospital for the disease");
        let cats = default_categories();
        let scores = categorize(&words, &cats);
        assert!(!scores.is_empty());
        assert_eq!(scores[0].name, "health");
    }

    #[test]
    fn test_categorize_empty() {
        let words: Vec<String> = vec![];
        let cats = default_categories();
        let scores = categorize(&words, &cats);
        assert!(scores.is_empty());
    }

    #[test]
    fn test_categorize_no_match() {
        let words = to_words("xyzzy plugh abracadabra");
        let cats = default_categories();
        let scores = categorize(&words, &cats);
        assert!(scores.is_empty());
    }

    #[test]
    fn test_summarize_basic() {
        let text = "The economy is struggling . \
                     Unemployment is rising and the stock market is falling . \
                     Interest rate changes affect the market . \
                     The weather is nice today .";
        let words = to_words(text);
        let cats = default_categories();
        let scores = categorize(&words, &cats);
        let summary = summarize(&words, &scores, &cats);
        // Should produce some summary (not the "no summary" fallback)
        assert_ne!(summary, "<no summary>");
    }

    #[test]
    fn test_summarize_empty() {
        let words: Vec<String> = vec![];
        let scores: Vec<CategoryScore> = vec![];
        let cats = default_categories();
        let summary = summarize(&words, &scores, &cats);
        assert_eq!(summary, "<no summary>");
    }

    #[test]
    fn test_default_categories_count() {
        let cats = default_categories();
        assert_eq!(cats.len(), 6);
    }

    #[test]
    fn test_categorize_case_insensitive() {
        let words = to_words("STOCK MARKET Debt ECONOMY");
        let cats = default_categories();
        let scores = categorize(&words, &cats);
        assert!(!scores.is_empty());
        assert_eq!(scores[0].name, "economy");
    }

    #[test]
    fn test_summarize_question_terminator() {
        let text = "The economy is struggling with debt and taxes ? \
                     Unemployment is rising and the stock market is falling ?";
        let words = to_words(text);
        let cats = default_categories();
        let scores = categorize(&words, &cats);
        let summary = summarize(&words, &scores, &cats);
        assert_ne!(summary, "<no summary>");
        assert!(summary.contains('?'));
    }

    #[test]
    fn test_scores_sorted_descending() {
        let words = to_words("The economy and stock market affect health patients treatment");
        let cats = default_categories();
        let scores = categorize(&words, &cats);
        for window in scores.windows(2) {
            assert!(
                window[0].score >= window[1].score,
                "Scores should be in descending order"
            );
        }
    }
}
