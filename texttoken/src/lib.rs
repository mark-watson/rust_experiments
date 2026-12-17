//! # texttoken
//!
//! Text tokenizer for NLP processing, ported from Common Lisp `myutils:tokenize-string`.
//!
//! ## Rust Concepts Covered
//!
//! - **Iterators**: Custom iteration over characters with `.chars()`
//! - **`Vec<String>`**: Dynamic arrays of owned strings
//! - **Builder pattern**: `TokenizerBuilder` for configurable tokenization
//! - **`char` comparisons**: explicit delimiter and discard sets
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

/// Default set of delimiter characters: each one ends the current token.
///
/// The apostrophe is deliberately *not* a delimiter, so contractions such
/// as "don't" and "I'm" stay in one piece.
const DEFAULT_DELIMITERS: &[char] = &[
    ' ', '\t', '\n', '\r', '.', ',', ';', ':', '!', '"', '?', '/', '(', ')', '-', '<', '>',
];

/// Characters that are thrown away rather than emitted as tokens. They are
/// also trimmed from the start and end of every token, which is how a quoted
/// word like `'hello'` becomes `hello`.
///
/// Delimiters that are *not* in this list (here `(` and `)`) are emitted as
/// one-character tokens of their own.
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

/// Tokenize a string but keep URI-safe delimiters (don't split on `/`, `?`, or `:`).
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
    // '.', '!', and '?' are not delimiters here (URLs contain them), but they
    // are trimmed from the ends of tokens so "today." becomes "today".
    const URI_DISCARD: &[char] = &[' ', '\t', '\n', '\r', ',', '.', '!', '?', '"', '\''];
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
        let mut tokens = Vec::new();
        let mut current_token = String::new();

        for ch in input.chars() {
            if self.delimiters.contains(&ch) {
                // A delimiter ends the word we have been building up.
                self.push_token(&mut tokens, &current_token);
                current_token.clear();
                // Delimiters that are not discarded become tokens themselves.
                if !self.discard.contains(&ch) {
                    tokens.push(ch.to_string());
                }
            } else {
                current_token.push(ch);
            }
        }

        // Don't forget the last word if the input does not end in a delimiter.
        self.push_token(&mut tokens, &current_token);
        tokens
    }

    /// Trim discard characters from both ends of `token` and, if anything
    /// is left, add it to `tokens`.
    fn push_token(&self, tokens: &mut Vec<String>, token: &str) {
        let trimmed = token.trim_matches(|c: char| self.discard.contains(&c));
        if !trimmed.is_empty() {
            tokens.push(trimmed.to_string());
        }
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
    fn test_contractions_and_quotes() {
        assert_eq!(
            tokenize("I'm sure they don't."),
            vec!["I'm", "sure", "they", "don't"]
        );
        assert_eq!(
            tokenize("He said 'hello' (twice)"),
            vec!["He", "said", "hello", "(", "twice", ")"]
        );
    }

    #[test]
    fn test_keep_uri_trims_sentence_punctuation() {
        let tokens = tokenize_keep_uri("Visit https://example.com/path?q=rust today.");
        assert_eq!(
            tokens,
            vec!["Visit", "https://example.com/path?q=rust", "today"]
        );
    }

    #[test]
    fn test_consecutive_and_trailing_delimiters() {
        assert_eq!(tokenize("hello,,,  world"), vec!["hello", "world"]);
        assert_eq!(tokenize("hello..."), vec!["hello"]);
        assert_eq!(tokenize(".,;:!?"), Vec::<String>::new());
    }
}
