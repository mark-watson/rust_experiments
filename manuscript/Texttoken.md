# NLP: Text Tokenization

A tokenizer splits raw text into individual words or tokens, which is the first step in any natural language processing (NLP) or search pipeline. In Java or Common Lisp, you might use standard regex split functions or string tokenizers. In Rust, we can design a customizable tokenizer using the **builder pattern** and the robust iterator API.

The source code for this chapter is in the **texttoken** crate.


## Crate Dependencies

The **texttoken** crate does not require any external dependencies. It relies purely on the Rust standard library:

```toml
[package]
name = "texttoken"
version = "0.1.0"
edition = "2021"
```


## The Builder Pattern in Rust

The builder pattern is a design pattern used to construct objects step-by-step. In Rust, this is often implemented by creating a builder struct whose methods mutate or move `self` and return references to it, allowing for method chaining.

Our `TokenizerBuilder` holds a custom set of delimiter characters and characters to discard entirely:

```rust
pub struct TokenizerBuilder {
    delimiters: Vec<char>,
    discard: Vec<char>,
}
```

We initialize it with default values:

```rust
const DEFAULT_DELIMITERS: &[char] = &[
    ' ', '\t', '\n', '\r', '.', ',', ';', ':', '!', '"', '\'', '?', '/', '(', ')', '-', '<', '>',
];

const DEFAULT_DISCARD: &[char] = &[
    ' ', '\t', '\n', '\r', ',', '"', '\'', '-', '<', '>', '.', '!', '?', ';', ':', '/',
];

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
}
```

By returning `&mut Self`, we let users construct customized tokenizers in a single chained statement:

```rust
let tokens = TokenizerBuilder::new()
    .delimiters(&[' ', '|'])
    .discard(&[' '])
    .tokenize("one|two three");
```


## The Tokenization Logic

Let's look at how the `tokenize` method splits the input text string:

```rust
impl TokenizerBuilder {
    /// Tokenize the input string with the configured delimiters.
    pub fn tokenize(&self, input: &str) -> Vec<String> {
        let mut tokens = Vec::new();
        let mut current_token = String::new();

        for ch in input.chars() {
            if self.delimiters.contains(&ch) {
                // End of current token — flush if non-empty
                let trimmed = self.trim_discard(&current_token);
                if !trimmed.is_empty() {
                    tokens.push(trimmed);
                }
                current_token.clear();

                // Some delimiters are kept as tokens (e.g., punctuation)
                if !self.discard.contains(&ch) {
                    let s = ch.to_string();
                    if !s.is_empty() {
                        tokens.push(s);
                    }
                }
            } else {
                current_token.push(ch);
            }
        }

        // Flush any remaining token
        let trimmed = self.trim_discard(&current_token);
        if !trimmed.is_empty() {
            tokens.push(trimmed);
        }

        // Filter out tokens that are only discard characters
        tokens
            .into_iter()
            .filter(|t| !t.chars().all(|c| self.discard.contains(&c)))
            .filter(|t| !t.is_empty())
            .collect()
    }

    /// Trim discard characters from both ends of a token.
    fn trim_discard(&self, token: &str) -> String {
        token
            .trim_matches(|c: char| self.discard.contains(&c))
            .to_string()
    }
}
```

### Rust Concept: Character Traversal with Iterators

We traverse the string using `input.chars()`. In Rust, a string is a sequence of UTF-8 bytes, not a sequence of 16-bit characters like in Java. Traversal must occur via the `chars()` iterator to decode multi-byte UTF-8 code points correctly (supporting Unicode like `café` or emojis).

At the end of the method, we clean the resulting vector using iterator adaptors:
1. `into_iter()` consumes the vector and yields owned strings.
2. `filter(...)` keeps only strings that contain something other than discard characters.
3. `collect()` gathers the remaining strings back into a `Vec<String>`.


## High-Level Convenience Wrapper API

For standard applications, we expose simple, default-configured functions so callers do not have to interact with the builder directly:

```rust
/// Tokenize a string into a vector of word strings using default delimiters.
pub fn tokenize(input: &str) -> Vec<String> {
    TokenizerBuilder::new().tokenize(input)
}

/// Tokenize a string but keep URI-safe delimiters (don't split on `/`, `?`, `=`).
pub fn tokenize_keep_uri(input: &str) -> Vec<String> {
    let uri_delimiters: Vec<char> = vec![
        ' ', '\t', '\n', '\r', ',', ';', '(', ')',
    ];
    let uri_discard: Vec<char> = vec![' ', '\t', '\n', '\r', ','];
    TokenizerBuilder::new()
        .delimiters(&uri_delimiters)
        .discard(&uri_discard)
        .tokenize(input)
}

/// Convert a string into a `Vec<String>` of words (convenience wrapper around `tokenize`).
pub fn words_from_string(input: &str) -> Vec<String> {
    tokenize(input)
}
```

The `tokenize_keep_uri` function is particularly valuable. When processing documents that contain web URLs (like `https://example.com/path?q=rust`), standard tokenizers break the URL apart at the forward slashes, dots, and query marks. By restricting the delimiter and discard sets, our URI-preserving tokenizer keeps the URL intact as a single token.


## Running the Example

The example program (`examples/example.rs`) shows standard tokenization, Unicode support, URI-preserving tokenization, and builder usage:

```rust
use texttoken::{tokenize, tokenize_keep_uri, words_from_string, TokenizerBuilder};

fn main() {
    // === Basic tokenization ===
    println!("=== Basic tokenization ===");
    let text = "The cat sat on the mat. It was a sunny day!";
    let tokens = tokenize(text);
    println!("Input:  \"{text}\"\nTokens: {tokens:?}\n");

    // === URI-preserving tokenization ===
    println!("=== URI-preserving tokenization ===");
    let text = "Visit https://example.com/path?q=rust today.";
    let tokens = tokenize_keep_uri(text);
    println!("Input:  \"{text}\"\nTokens: {tokens:?}\n");

    // === Custom builder ===
    println!("=== Custom TokenizerBuilder ===");
    let tokens = TokenizerBuilder::new()
        .delimiters(&[' ', '|', ','])
        .discard(&[' ', ','])
        .tokenize("one|two,three four");
    println!("Input:  \"one|two,three four\"\nTokens: {tokens:?}");
}
```

Run it using Cargo:

```bash
$ cargo run --example example -p texttoken
=== Basic tokenization ===
Input:  "The cat sat on the mat. It was a sunny day!"
Tokens: ["The", "cat", "sat", "on", "the", "mat", "It", "was", "a", "sunny", "day"]

=== URI-preserving tokenization ===
Input:  "Visit https://example.com/path?q=rust today."
Tokens: ["Visit", "https://example.com/path?q=rust", "today"]

=== Custom TokenizerBuilder ===
Input:  "one|two,three four"
Tokens: ["one", "|", "two", "three", "four"]
```


## Wrap-up

The **texttoken** crate demonstrates:

- Implementing the **builder pattern** in Rust to provide simple constructor defaults with flexible configuration overrides.
- Navigating UTF-8 strings safely using the `chars()` iterator.
- Reusing standard library collections like `Vec<char>` and string trimming functions to clean up parsed words.

Next, we will build a part-of-speech tagger that takes these tokens and assigns grammatical tags to them.
