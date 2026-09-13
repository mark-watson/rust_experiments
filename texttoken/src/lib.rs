//! # texttoken
//!
//! Text tokenizer for NLP processing, ported from Common Lisp `myutils:tokenize-string`.
//!
//! ## Rust Concepts Covered
//!
//! - **Iterators**: Custom iteration over characters with `.chars()`
//! - **`Vec<String>`**: Dynamic arrays of owned strings
//! - **Builder pattern**: `TokenizerBuilder` for configurable tokenization
//! - **`char` methods**: `.is_alphanumeric()`, `.is_whitespace()`
//! - **Closures**: Used with `.filter()`, `.map()`, `.any()`
//!
//! ## Example
//!
//! ```rust
//! use texttoken::tokenize;
//!
//! let tokens = tokenize("The cat sat on the mat.");
//! assert_eq!(tokens, vec!["The", "cat", "sat", "on", "the", "mat"]);
//! ```

/// Default set of delimiter characters for tokenization.
const DEFAULT_DELIMITERS: &[char] = &[
    ' ', '\t', '\n', '\r', '.', ',', ';', ':', '!', '"', '\'', '?', '/', '(', ')', '-', '<', '>',
];

/// Characters to discard entirely (not kept as tokens).
const DEFAULT_DISCARD: &[char] = &[
    ' ', '\t', '\n', '\r', ',', '"', '\'', '-', '<', '>', '.', '!', '?', ';', ':', '/',
];

/// Tokenize a string into a vector of word strings using default delimiters.
///
/// This is the main entry point, equivalent to CL `(myutils:tokenize-string str)`.
///
/// Splits on punctuation and whitespace, discards empty tokens and
/// tokens consisting solely of discard characters.
///
/// # Examples
///
/// ```
/// let tokens = texttoken::tokenize("Hello, world! How are you?");
/// assert_eq!(tokens, vec!["Hello", "world", "How", "are", "you"]);
/// ```
pub fn tokenize(input: &str) -> Vec<String> {
    TokenizerBuilder::new().tokenize(input)
}

/// Tokenize a string but keep URI-safe delimiters (don't split on `/`, `?`, `=`).
///
/// Useful when the input may contain URLs that should not be broken apart.
///
/// # Examples
///
/// ```
/// let tokens = texttoken::tokenize_keep_uri("Visit https://example.com/path today.");
/// assert!(tokens.iter().any(|t| t.contains("https://example.com/path")));
/// ```
pub fn tokenize_keep_uri(input: &str) -> Vec<String> {
    const URI_DELIMITERS: &[char] = &[' ', '\t', '\n', '\r', ',', ';', '(', ')'];
    const URI_DISCARD: &[char] = &[' ', '\t', '\n', '\r', ','];
    TokenizerBuilder::new()
        .delimiters(URI_DELIMITERS)
        .discard(URI_DISCARD)
        .tokenize(input)
}

/// Convert a string into a `Vec<String>` of words (convenience wrapper around `tokenize`).
///
/// Equivalent to CL `(myutils:words-from-string str)`.
pub fn words_from_string(input: &str) -> Vec<String> {
    tokenize(input)
}

// ---------------------------------------------------------------------------
// Builder Pattern
// ---------------------------------------------------------------------------

/// A configurable tokenizer using the builder pattern.
///
/// # Rust Concept: Builder Pattern
///
/// The builder pattern lets you construct complex objects step-by-step.
/// Each method returns `&mut Self` so calls can be chained.
///
/// ```
/// use texttoken::TokenizerBuilder;
///
/// let tokens = TokenizerBuilder::new()
///     .delimiters(&[' ', ',', '.'])
///     .discard(&[' ', ',', '.'])
///     .tokenize("Hello, world.");
/// assert_eq!(tokens, vec!["Hello", "world"]);
/// ```
pub struct TokenizerBuilder {
    delimiters: Vec<char>,
    discard: Vec<char>,
}

impl TokenizerBuilder {
    /// Create a new builder with default delimiters and discard sets.
    pub fn new() -> Self {
        Self {
            delimiters: DEFAULT_DELIMITERS.to_vec(),
            discard: DEFAULT_DISCARD.to_vec(),
        }
    }

    /// Set custom delimiter characters.
    pub fn delimiters(&mut self, delims: &[char]) -> &mut Self {
        self.delimiters = delims.to_vec();
        self
    }

    /// Set custom discard characters.
    pub fn discard(&mut self, disc: &[char]) -> &mut Self {
        self.discard = disc.to_vec();
        self
    }

    /// Tokenize the input string with the configured delimiters.
    ///
    /// Delimiters in `discard` only split tokens; other delimiters are
    /// also emitted as single-character tokens.
    pub fn tokenize(&self, input: &str) -> Vec<String> {
        use std::collections::HashSet;
        let delimiters: HashSet<char> = self.delimiters.iter().copied().collect();
        let discard: HashSet<char> = self.discard.iter().copied().collect();
        let trim = |token: &str| {
            token
                .trim_matches(|c: char| discard.contains(&c))
                .to_string()
        };

        let mut tokens = Vec::new();
        let mut current_token = String::new();

        for ch in input.chars() {
            if delimiters.contains(&ch) {
                let trimmed = trim(&current_token);
                if !trimmed.is_empty() {
                    tokens.push(trimmed);
                }
                current_token.clear();
                if !discard.contains(&ch) {
                    tokens.push(ch.to_string());
                }
            } else {
                current_token.push(ch);
            }
        }

        let trimmed = trim(&current_token);
        if !trimmed.is_empty() {
            tokens.push(trimmed);
        }

        tokens
            .into_iter()
            .filter(|t| !t.chars().all(|c| discard.contains(&c)))
            .collect()
    }
}

impl Default for TokenizerBuilder {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenize_simple() {
        let tokens = tokenize("The cat sat on the mat.");
        assert_eq!(tokens, vec!["The", "cat", "sat", "on", "the", "mat"]);
    }

    #[test]
    fn test_tokenize_punctuation() {
        let tokens = tokenize("Hello, world! How are you?");
        assert_eq!(tokens, vec!["Hello", "world", "How", "are", "you"]);
    }

    #[test]
    fn test_tokenize_multiline() {
        let tokens = tokenize("Line one.\nLine two.");
        assert_eq!(tokens, vec!["Line", "one", "Line", "two"]);
    }

    #[test]
    fn test_tokenize_empty() {
        let tokens = tokenize("");
        assert!(tokens.is_empty());
    }

    #[test]
    fn test_tokenize_whitespace_only() {
        let tokens = tokenize("   \t\n  ");
        assert!(tokens.is_empty());
    }

    #[test]
    fn test_words_from_string() {
        let words = words_from_string("President Bush went to China.");
        assert_eq!(words, vec!["President", "Bush", "went", "to", "China"]);
    }

    #[test]
    fn test_builder_custom_delimiters() {
        let tokens = TokenizerBuilder::new()
            .delimiters(&[' ', '|'])
            .discard(&[' '])
            .tokenize("one|two three");
        assert_eq!(tokens, vec!["one", "|", "two", "three"]);
    }

    #[test]
    fn test_tokenize_keep_uri() {
        let tokens = tokenize_keep_uri("See https://example.com/path today");
        // URI should not be split on '/' or '.'
        assert!(tokens
            .iter()
            .any(|t| t.contains("https://example.com/path")));
    }

    #[test]
    fn test_unicode() {
        let tokens = tokenize("café résumé naïve");
        assert_eq!(tokens, vec!["café", "résumé", "naïve"]);
    }

    #[test]
    fn test_consecutive_and_trailing_delimiters() {
        assert_eq!(tokenize("hello,,,  world"), vec!["hello", "world"]);
        assert_eq!(tokenize("hello..."), vec!["hello"]);
        assert_eq!(tokenize(".,;:!?"), Vec::<String>::new());
    }
}
