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
//! 3. If still not found, default to "NN" (singular noun)
//! 4. Apply 8 Brill-style transformation rules to correct tags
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

/// Global lexicon: word → first (most likely) POS tag.
///
/// # Rust Concept: `OnceLock`
///
/// `OnceLock` provides thread-safe, lazy one-time initialization.
/// The lexicon is parsed once on first access and shared immutably.
///
/// Both keys and values are `&'static str` slices that point directly into
/// `LEXICON_DATA`, so building the map copies no string data at all.
static LEXICON: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();

/// Get or initialize the lexicon HashMap.
fn get_lexicon() -> &'static HashMap<&'static str, &'static str> {
    LEXICON.get_or_init(|| {
        let mut map = HashMap::new();
        for line in LEXICON_DATA.lines() {
            // Format: "word<TAB>TAG1 TAG2 ..." -- the first tag is the most common.
            if let Some((word, tags)) = line.trim().split_once('\t') {
                if let Some(first_tag) = tags.split_whitespace().next() {
                    map.insert(word, first_tag);
                }
            }
        }
        map
    })
}

/// Look up a word's tag: exact spelling first, then lowercase.
///
/// Returns `None` if the word is not in the lexicon.
fn lookup(word: &str) -> Option<&'static str> {
    let lexicon = get_lexicon();
    // `copied()` turns `Option<&&str>` into `Option<&str>`.
    // The lowercase lookup allocates a new String, so only do it on a miss.
    lexicon
        .get(word)
        .or_else(|| lexicon.get(word.to_lowercase().as_str()))
        .copied()
}

/// Bracket characters, which are tagged as themselves (e.g. "(" → "(").
const BRACKETS: [&str; 6] = ["(", ")", "[", "]", "{", "}"];

/// Does this word look like a number, e.g. "42", "3.14", or "1,000"?
fn is_number(word: &str) -> bool {
    word.chars().any(|c| c.is_ascii_digit()) && word.replace(',', "").parse::<f64>().is_ok()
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
    let mut tags: Vec<String> = Vec::with_capacity(words.len());

    // Tags are `&'static str`: they either come from the lexicon or are
    // string literals like "NN", so we never need to allocate while
    // applying the rules.
    let mut previous_tag: &str = "";

    for (k, word) in words.iter().enumerate() {
        let word: &str = word;

        // Look the word up; brackets are tagged as themselves; anything else
        // unknown defaults to singular noun, the most common tag in English.
        let mut tag: &str = lookup(word)
            .or_else(|| BRACKETS.iter().find(|b| **b == word).copied())
            .unwrap_or("NN");

        // --- Transformation Rules ---

        // Rule 1: DT followed by VBD/VBP/VB → change verb to NN ("the run")
        if previous_tag == "DT" && matches!(tag, "VBD" | "VBP" | "VB") {
            tag = "NN";
        }

        // Rule 2: A "noun" that is really a number → CD ("3.14", "1,000")
        if tag.starts_with('N') && is_number(word) {
            tag = "CD";
        }

        // Rule 3: Noun ending in "ed" → past participle VBN
        if tag.starts_with('N') && word.ends_with("ed") && word.len() > 2 {
            tag = "VBN";
        }

        // Rule 4: Any word ending in "ly" → adverb RB ("quickly")
        if word.ends_with("ly") && word.len() > 2 {
            tag = "RB";
        }

        // Rule 5: Common noun ending in "al" → adjective JJ ("tropical")
        if matches!(tag, "NN" | "NNS") && word.ends_with("al") && word.len() > 2 {
            tag = "JJ";
        }

        // Rule 6: Noun preceded by "would" → verb VB ("would run")
        if tag.starts_with("NN") && k > 0 && words[k - 1].eq_ignore_ascii_case("would") {
            tag = "VB";
        }

        // Rule 7: Singular noun ending in "s" → plural NNS ("cats")
        if tag == "NN" && word.ends_with('s') && word.len() > 1 {
            tag = "NNS";
        }

        // Rule 8: Noun ending in "ing" → gerund VBG ("running")
        if tag.starts_with("NN") && word.ends_with("ing") && word.len() > 3 {
            tag = "VBG";
        }

        previous_tag = tag;
        tags.push(tag.to_string());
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
        assert_eq!(tag(&["3.14"])[0], "CD");
        assert_eq!(tag(&["1,000"])[0], "CD");
        // Abbreviations containing "." are not numbers.
        assert_eq!(tag(&["U.S."])[0], "NNP");
        assert_eq!(tag(&["Mr."])[0], "NNP");
    }

    #[test]
    fn test_adjective_al_rule() {
        // "geospatial" is not in the lexicon: NN by default, then rule 5 → JJ
        assert_eq!(tag(&["geospatial"])[0], "JJ");
    }

    #[test]
    fn test_common_lowercase_words() {
        assert_eq!(
            tag(&["a", "cat", "was", "here"]),
            vec!["DT", "NN", "VBD", "RB"]
        );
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
        assert_eq!(lexicon.get("the"), Some(&"DT"));
    }
}
