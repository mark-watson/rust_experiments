//! # fasttag
//!
//! A rule-based part-of-speech (POS) tagger ported from the Common Lisp `fasttag` library.
//!
//! ## Rust Concepts Covered
//!
//! - **`include_str!`**: Compile-time file embedding (no runtime I/O needed)
//! - **`std::sync::OnceLock`**: Lazy, thread-safe one-time initialization
//! - **`HashMap`**: Fast lexicon lookup
//! - **Lifetime annotations**: Implicit lifetimes in function signatures
//! - **`match` expressions**: Pattern matching for rule application
//!
//! ## Algorithm
//!
//! 1. Look up each word in a lexicon (loaded from TSV at compile time)
//! 2. If not found, try lowercase
//! 3. Apply 8 Brill-style transformation rules to correct tags
//!
//! ## Example
//!
//! ```rust
//! use fasttag::tag;
//!
//! let result = tag(&["the", "cat", "ran"]);
//! assert_eq!(result, vec!["DT", "NN", "VBD"]);
//! ```

use std::collections::HashMap;
use std::sync::OnceLock;

/// The lexicon TSV data, embedded at compile time via `include_str!`.
///
/// # Rust Concept: `include_str!`
///
/// This macro reads a file relative to the source file at **compile time**
/// and includes it as a `&'static str`. No runtime file I/O is needed.
/// The data becomes part of the compiled binary.
static LEXICON_DATA: &str = include_str!("../data/lexicon.tsv");

/// Global lexicon: word → first POS tag.
///
/// # Rust Concept: `OnceLock`
///
/// `OnceLock` provides thread-safe, lazy one-time initialization.
/// The lexicon is parsed once on first access and shared immutably.
static LEXICON: OnceLock<HashMap<String, String>> = OnceLock::new();

/// Get or initialize the lexicon HashMap.
fn get_lexicon() -> &'static HashMap<String, String> {
    LEXICON.get_or_init(|| {
        let mut map = HashMap::new();
        for line in LEXICON_DATA.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            // Format: "word\tTAG1 TAG2 ..."
            if let Some((word, tags)) = line.split_once('\t') {
                // Store the first tag (primary POS)
                if let Some(first_tag) = tags.split_whitespace().next() {
                    map.insert(word.to_string(), first_tag.to_string());
                }
            }
        }
        map
    })
}

/// Tag a slice of words with their part-of-speech tags.
///
/// Returns a `Vec<String>` of POS tags, one per input word.
///
/// # Algorithm
///
/// For each word:
/// 1. Look up in lexicon (exact match, then lowercase)
/// 2. Default to "NN" (noun) if not found
/// 3. Apply 8 Brill-style transformation rules
///
/// # Examples
///
/// ```
/// let tags = fasttag::tag(&["the", "cat", "ran"]);
/// assert_eq!(tags, vec!["DT", "NN", "VBD"]);
/// ```
pub fn tag(words: &[&str]) -> Vec<String> {
    let lexicon = get_lexicon();
    let len = words.len();
    let mut tags: Vec<String> = Vec::with_capacity(len);

    let mut last_tag = String::new();

    for (k, word) in words.iter().enumerate() {
        // Lexicon lookup: try exact case first, then lowercase
        // (lowercase allocates, so only do it on a miss)
        let mut r = lexicon.get(*word).cloned();
        if r.is_none() {
            r = lexicon.get(&word.to_lowercase()).cloned();
        }

        // Bracket/paren handling
        if r.is_none() && matches!(*word, "(" | ")" | "[" | "]" | "{" | "}") {
            r = Some(word.to_string());
        }

        // Default to "NN" if not found
        let mut tag = r.unwrap_or_else(|| "NN".to_string());

        // --- Transformation Rules ---

        // Rule 1: DT followed by VBD/VBP/VB → change verb to NN
        if last_tag == "DT" && (tag == "VBD" || tag == "VBP" || tag == "VB") {
            tag = "NN".to_string();
        }

        // Rule 2: Number detection — word contains "." and len > 1
        if word.contains('.') && word.len() > 1 {
            tag = "CD".to_string();
        }

        // Rule 3: Noun ending in "ed" → past participle VBN
        if tag.starts_with('N') && word.ends_with("ed") && word.len() > 2 {
            tag = "VBN".to_string();
        }

        // Rule 4: Word ending in "ly" → adverb RB
        if word.ends_with("ly") && word.len() > 2 {
            tag = "RB".to_string();
        }

        // Rule 5: Common noun ending in "al" → adverb RB
        if (tag == "NN" || tag == "NNS") && word.ends_with("al") && word.len() > 2 {
            tag = "RB".to_string();
        }

        // Rule 6: Noun preceded by "would" → verb VB
        if tag.starts_with("NN") && k > 0 && words[k - 1].eq_ignore_ascii_case("would") {
            tag = "VB".to_string();
        }

        // Rule 7: Singular noun ending in "s" → plural NNS
        if tag == "NN" && word.ends_with('s') && word.len() > 1 {
            tag = "NNS".to_string();
        }

        // Rule 8: Noun ending in "ing" → gerund VBG
        if tag.starts_with("NN") && word.ends_with("ing") && word.len() > 3 {
            tag = "VBG".to_string();
        }

        last_tag = tag.clone();
        tags.push(tag);
    }

    tags
}

/// Convenience function: tag a string (tokenized by whitespace) with POS tags.
///
/// Returns a vector of `(word, tag)` pairs.
///
/// # Examples
///
/// ```
/// let pairs = fasttag::tag_string("The cat ran quickly");
/// for (word, tag) in &pairs {
///     println!("{word}/{tag}");
/// }
/// ```
pub fn tag_string(input: &str) -> Vec<(String, String)> {
    let words: Vec<&str> = input.split_whitespace().collect();
    let tags = tag(&words);
    words
        .into_iter()
        .zip(tags)
        .map(|(w, t)| (w.to_string(), t))
        .collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_tagging() {
        let tags = tag(&["the", "cat", "ran"]);
        assert_eq!(tags.len(), 3);
        assert_eq!(tags[0], "DT"); // determiner
    }

    #[test]
    fn test_sentence() {
        let tags = tag(&["President", "Bush", "went", "to", "China"]);
        assert_eq!(tags.len(), 5);
        assert_eq!(tags[3], "TO"); // "to" should be tagged TO
    }

    #[test]
    fn test_adverb_ly_rule() {
        let tags = tag(&["He", "ran", "quickly"]);
        // "quickly" ends with "ly" → should be RB
        let last = tags.last().unwrap();
        assert_eq!(last, "RB");
    }

    #[test]
    fn test_gerund_ing_rule() {
        let tags = tag(&["running"]);
        assert_eq!(tags[0], "VBG");
    }

    #[test]
    fn test_plural_s_rule() {
        // "cats" not in lexicon → defaults to NN, then rule 7 → NNS
        let tags = tag(&["cats"]);
        assert_eq!(tags[0], "NNS");
    }

    #[test]
    fn test_tag_string() {
        let pairs = tag_string("The cat sat");
        assert_eq!(pairs.len(), 3);
        assert_eq!(pairs[0].0, "The");
        assert_eq!(pairs[0].1, "DT");
    }

    #[test]
    fn test_number_detection() {
        let tags = tag(&["3.14"]);
        assert_eq!(tags[0], "CD");
    }

    #[test]
    fn test_empty_input() {
        assert!(tag(&[]).is_empty());
        assert!(tag_string("").is_empty());
    }

    #[test]
    fn test_case_insensitive_lookup() {
        assert_eq!(tag(&["The"])[0], "DT");
        assert_eq!(tag(&["THE"])[0], "DT");
    }

    #[test]
    fn test_would_rule() {
        assert_eq!(tag(&["would", "run"])[1], "VB");
        assert_eq!(tag(&["Would", "run"])[1], "VB");
    }

    #[test]
    fn test_brackets() {
        assert_eq!(tag(&["("])[0], "(");
        assert_eq!(tag(&["]"])[0], "]");
    }

    #[test]
    fn test_lexicon_loads() {
        let lexicon = get_lexicon();
        assert!(!lexicon.is_empty(), "Lexicon should not be empty");
        // "the" is almost certainly in any English lexicon
        assert!(lexicon.contains_key("the"), "Lexicon should contain 'the'");
    }
}
