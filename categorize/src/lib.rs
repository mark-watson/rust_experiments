//! # categorize
//!
//! Text categorization and extractive summarization, ported from Common Lisp
//! `categorize_summarize`.
//!
//! ## Rust Concepts Covered
//!
//! - **Structs**: `Category`, `CategoryScore`, `SentenceScore`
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
//! let text = "The stock market crashed and the economy is in recession.";
//! let words = categorize::words_from_text(text);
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
    /// Position of the sentence in the original document (0 = first).
    pub position: usize,
    pub text: String,
    pub score: f64,
}

// ---------------------------------------------------------------------------
// Tokenizing
// ---------------------------------------------------------------------------

/// Split text into words, with sentence punctuation (`. ! ? ; ,`) as
/// separate tokens.
///
/// `summarize` needs to see sentence-ending punctuation as its own token, so
/// `"Prices rose."` becomes `["Prices", "rose", "."]`.
///
/// # Examples
///
/// ```
/// let words = categorize::words_from_text("Prices rose, sharply. Why?");
/// assert_eq!(words, vec!["Prices", "rose", ",", "sharply", ".", "Why", "?"]);
/// ```
pub fn words_from_text(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    for raw in text.split_whitespace() {
        // Peel trailing punctuation off the end of the word, e.g. "rose,"
        let word = raw.trim_end_matches(['.', '!', '?', ';', ',']);
        if !word.is_empty() {
            words.push(word.to_string());
        }
        // Each punctuation character we removed becomes its own token.
        for ch in raw[word.len()..].chars() {
            words.push(ch.to_string());
        }
    }
    words
}

// ---------------------------------------------------------------------------
// Default categories (inline data — no external files)
// ---------------------------------------------------------------------------

/// Build a `Category` from a name and a list of `(keyword, weight)` pairs.
///
/// This small helper keeps the data tables below easy to read: we write
/// plain `&str` literals and convert them to owned `String`s in one place.
pub fn category(name: &str, keywords: &[(&str, f64)]) -> Category {
    Category {
        name: name.to_string(),
        keywords: keywords
            .iter()
            .map(|&(word, weight)| (word.to_string(), weight))
            .collect(),
    }
}

/// Return the built-in set of topic categories with keyword weights.
///
/// Derived from the CL `categorize_summarize` data tables.
pub fn default_categories() -> Vec<Category> {
    vec![
        category(
            "economy",
            &[
                ("debt", 3826.0),
                ("money", 1809.0),
                ("business", 1631.0),
                ("tax", 1572.0),
                ("poverty", 1512.0),
                ("economy", 1097.0),
                ("corporate", 1038.0),
                ("credit", 889.0),
                ("budget", 889.0),
                ("government", 889.0),
                ("spending", 800.0),
                ("consumer", 800.0),
                ("prices", 711.0),
                ("financial", 652.0),
                ("economic", 622.0),
                ("jobs", 622.0),
                ("income", 593.0),
                ("price", 563.0),
                ("interest", 563.0),
                ("rate", 533.0),
                ("market", 533.0),
                ("stock", 504.0),
                ("taxes", 504.0),
                ("markets", 474.0),
                ("insurance", 474.0),
                ("company", 474.0),
                ("gdp", 415.0),
                ("mortgage", 504.0),
            ],
        ),
        category(
            "health",
            &[
                ("health", 3500.0),
                ("medical", 2800.0),
                ("disease", 2400.0),
                ("patients", 2200.0),
                ("treatment", 2000.0),
                ("hospital", 1800.0),
                ("doctor", 1600.0),
                ("clinical", 1400.0),
                ("drug", 1200.0),
                ("cancer", 1100.0),
                ("symptoms", 1000.0),
                ("diagnosis", 950.0),
                ("therapy", 900.0),
                ("surgery", 850.0),
                ("vaccine", 800.0),
                ("infection", 750.0),
                ("medicine", 700.0),
                ("pharmaceutical", 650.0),
                ("nurse", 600.0),
                ("wellness", 550.0),
            ],
        ),
        category(
            "politics",
            &[
                ("president", 3200.0),
                ("congress", 2800.0),
                ("election", 2600.0),
                ("vote", 2400.0),
                ("democrat", 2200.0),
                ("republican", 2200.0),
                ("senator", 2000.0),
                ("political", 1800.0),
                ("campaign", 1600.0),
                ("legislation", 1400.0),
                ("policy", 1200.0),
                ("governor", 1100.0),
                ("party", 1000.0),
                ("conservative", 950.0),
                ("liberal", 900.0),
                ("reform", 850.0),
                ("bill", 800.0),
                ("amendment", 750.0),
                ("debate", 700.0),
                ("administration", 650.0),
            ],
        ),
        category(
            "technology",
            &[
                ("software", 3200.0),
                ("computer", 2800.0),
                ("internet", 2600.0),
                ("data", 2400.0),
                ("digital", 2200.0),
                ("technology", 2000.0),
                ("algorithm", 1800.0),
                ("programming", 1600.0),
                ("artificial", 1400.0),
                ("intelligence", 1400.0),
                ("machine", 1200.0),
                ("learning", 1200.0),
                ("cloud", 1100.0),
                ("network", 1000.0),
                ("database", 950.0),
                ("security", 900.0),
                ("code", 850.0),
                ("hardware", 800.0),
                ("processor", 750.0),
                ("silicon", 700.0),
            ],
        ),
        category(
            "sports",
            &[
                ("game", 3000.0),
                ("team", 2800.0),
                ("player", 2600.0),
                ("season", 2400.0),
                ("championship", 2200.0),
                ("coach", 2000.0),
                ("score", 1800.0),
                ("league", 1600.0),
                ("football", 1400.0),
                ("basketball", 1400.0),
                ("baseball", 1400.0),
                ("soccer", 1400.0),
                ("win", 1200.0),
                ("match", 1100.0),
                ("tournament", 1000.0),
                ("athlete", 950.0),
                ("stadium", 900.0),
                ("training", 850.0),
                ("record", 800.0),
            ],
        ),
        category(
            "science",
            &[
                ("research", 3200.0),
                ("study", 2800.0),
                ("experiment", 2600.0),
                ("theory", 2400.0),
                ("scientist", 2200.0),
                ("discovery", 2000.0),
                ("physics", 1800.0),
                ("chemistry", 1600.0),
                ("biology", 1400.0),
                ("evolution", 1200.0),
                ("quantum", 1100.0),
                ("atom", 1000.0),
                ("molecule", 950.0),
                ("genome", 900.0),
                ("hypothesis", 850.0),
                ("laboratory", 800.0),
                ("observation", 750.0),
                ("evidence", 700.0),
                ("species", 650.0),
                ("climate", 600.0),
            ],
        ),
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
/// `words` should contain sentence punctuation as separate tokens; use
/// [`words_from_text`] to produce them. Returns the best sentences (up to 3),
/// in their original document order, joined into a summary string.
///
/// # Rust Concept: `sort_by`, `truncate`, and `sort_by_key`
///
/// We sort by score, `truncate` the `Vec` to the best three in place, then
/// sort again by position to restore document order.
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
    let mut position = 0;

    for w in words {
        if let Some(&weight) = weight_map.get(&w.to_lowercase()) {
            score += weight;
        }
        current_sentence.push(w.clone());

        let end_of_sentence = matches!(w.as_str(), "." | "!" | "?" | ";");
        if end_of_sentence {
            let len = current_sentence.len();
            // Skip fragments and run-on sentences.
            if len > 4 && len < 30 {
                // Keyword density: score per word, so long sentences
                // don't win just by being long.
                let sentence_score = score / (1 + len) as f64;
                if sentence_score > 0.4 {
                    sentences.push(SentenceScore {
                        position,
                        text: join_words(&current_sentence),
                        score: sentence_score,
                    });
                }
            }
            current_sentence.clear();
            score = 0.0;
            position += 1;
        }
    }

    if sentences.is_empty() {
        return "<no summary>".to_string();
    }

    // Keep the 3 best sentences...
    sentences.sort_by(|a, b| b.score.total_cmp(&a.score));
    sentences.truncate(3);
    // ...but show them in the order they appeared in the document.
    sentences.sort_by_key(|s| s.position);

    sentences
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<&str>>()
        .join(" ")
}

/// Join tokens back into a sentence, attaching punctuation to the
/// previous word: `["Prices", "rose", "."]` → `"Prices rose."`.
fn join_words(words: &[String]) -> String {
    let mut text = String::new();
    for w in words {
        let is_punctuation = matches!(w.as_str(), "." | "!" | "?" | ";" | ",");
        if !text.is_empty() && !is_punctuation {
            text.push(' ');
        }
        text.push_str(w);
    }
    text
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn to_words(s: &str) -> Vec<String> {
        words_from_text(s)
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
    fn test_summary_keeps_document_order() {
        let text = "Debt and taxes hurt the economy and the budget. \
                    The weather is nice today and the sun is out. \
                    Interest rate changes affect the stock market.";
        let words = to_words(text);
        let cats = default_categories();
        let scores = categorize(&words, &cats);
        let summary = summarize(&words, &scores, &cats);
        let first = summary.find("Debt").expect("first sentence in summary");
        let last = summary.find("Interest").expect("last sentence in summary");
        assert!(
            first < last,
            "summary should keep document order: {summary}"
        );
        assert!(!summary.contains("weather"));
    }

    #[test]
    fn test_words_from_text() {
        assert_eq!(
            words_from_text("Hi there. Bye!"),
            vec!["Hi", "there", ".", "Bye", "!"]
        );
        assert!(words_from_text("  ").is_empty());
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
