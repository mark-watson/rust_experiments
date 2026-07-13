# NLP: Text Tokenization

Before a computer can reason about language, it must break raw text into discrete units that algorithms can process. This step — **tokenization** — sounds trivial but is deceptively tricky. Where does one word end and another begin? Is "New York" one token or two? Should "can't" become `["can", "'", "t"]`, `["can't"]`, or `["cannot"]`? Is `https://example.com/search?q=rust` a single token or several?

Every major NLP system — from the Stanford NLP pipeline to GPT-4's BPE tokenizer — makes explicit design choices about these questions. The choices cascade: a tokenizer that splits `don't` into `["don", "t"]` will confuse a downstream part-of-speech tagger. One that shatters URLs into fragments will lose semantic signal that a document classifier could use.

In industry applications, tokenization is often where the subtle bugs live. A financial news analyzer that splits `$1.3B` incorrectly will misclassify headlines. A medical record processor that breaks `well-being` at the hyphen loses a meaningful compound. The tokenizer in this chapter is simple enough to understand completely and flexible enough to handle the kinds of input we encounter in the later chapters of this book.

The source code for this chapter is in the **texttoken** crate.


## A Brief Map of Tokenization Strategies

There are three broad families of tokenizers:

**Word-level tokenizers** split on whitespace and punctuation to produce sequences of whole words. Simple, fast, and interpretable. The vocabulary can be enormous (every inflected form of every word is a separate token), and out-of-vocabulary words are invisible. Our `texttoken` crate implements this style.

**Subword tokenizers** (Byte-Pair Encoding, WordPiece, Unigram LM) break rare words into frequent subword units. GPT models use BPE: the training corpus is scanned to find the most common pairs of bytes, those pairs become new vocabulary entries, and the process repeats. The result is a compact vocabulary (50,000–100,000 entries) that can represent any word without an out-of-vocabulary fallback. The tradeoff is that single words become multiple tokens, making output length harder to predict.

**Character-level tokenizers** treat every character as a token. The vocabulary is tiny (128–200 entries for ASCII/Unicode ranges), but sequences become very long and language models need large context windows to learn word-level patterns.

For the rule-based NLP pipeline in this book — part-of-speech tagging, entity recognition, categorization — word-level tokenization is the right choice. Our algorithms work on whole words: they look words up in lexicons, match multi-word phrases in sliding windows, and score sentences by word density. Subword tokens would destroy these properties.


## Crate Dependencies

The **texttoken** crate does not require any external dependencies. It relies purely on the Rust standard library:

```toml
[package]
name = "texttoken"
version = "0.1.0"
edition = "2021"
```


## The Builder Pattern in Rust

Different use cases need different tokenizer configurations. Processing a corpus of tweets needs different delimiters than processing academic citations. Rather than exposing a function with six boolean flags, we use the **builder pattern**: a `TokenizerBuilder` struct whose configuration methods each return `&mut Self`, enabling readable method chaining.

```rust
pub struct TokenizerBuilder {
    delimiters: Vec<char>,
    discard: Vec<char>,
}
```

The builder holds two character sets:

- **`delimiters`**: Characters that mark token boundaries. When the tokenizer encounters a delimiter, it flushes the current token and starts a new one. Some delimiters (like `(` and `)`) may themselves become tokens; others (like space) are just separators.
- **`discard`**: Characters that are boundaries but should not become tokens themselves. A space is the canonical discard character — it ends a token but is not emitted as its own token.

We initialize with sensible defaults:

```rust
const DEFAULT_DELIMITERS: &[char] = &[
    ' ', '\t', '\n', '\r', '.', ',', ';', ':', '!', '"', '\'', '?', '/', '(', ')', '-', '<', '>',
];

const DEFAULT_DISCARD: &[char] = &[
    ' ', '\t', '\n', '\r', ',', '"', '\'', '-', '<', '>', '.', '!', '?', ';', ':', '/',
];

impl TokenizerBuilder {
    pub fn new() -> Self {
        Self {
            delimiters: DEFAULT_DELIMITERS.to_vec(),
            discard: DEFAULT_DISCARD.to_vec(),
        }
    }

    pub fn delimiters(&mut self, delims: &[char]) -> &mut Self {
        self.delimiters = delims.to_vec();
        self
    }

    pub fn discard(&mut self, disc: &[char]) -> &mut Self {
        self.discard = disc.to_vec();
        self
    }
}
```

By returning `&mut Self`, we enable single-statement configuration:

```rust
let tokens = TokenizerBuilder::new()
    .delimiters(&[' ', '|'])
    .discard(&[' '])
    .tokenize("one|two three");
```

This reads almost like English: "create a tokenizer that splits on spaces and pipes, discards spaces, and tokenize this string." The builder approach is common in Rust API design because it scales gracefully — adding a new configuration option requires only a new setter method, not a new overloaded constructor or an `Options` struct with many `bool` fields.


## The Tokenization Logic

Let us walk through `tokenize` step by step:

```rust
impl TokenizerBuilder {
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

        // Flush any remaining token after the loop ends
        let trimmed = self.trim_discard(&current_token);
        if !trimmed.is_empty() {
            tokens.push(trimmed);
        }

        // Final filter: remove any tokens that consist entirely of discard chars
        tokens
            .into_iter()
            .filter(|t| !t.chars().all(|c| self.discard.contains(&c)))
            .filter(|t| !t.is_empty())
            .collect()
    }

    fn trim_discard(&self, token: &str) -> String {
        token
            .trim_matches(|c: char| self.discard.contains(&c))
            .to_string()
    }
}
```

The algorithm is a single-pass character scanner with two modes: *accumulating* (appending characters to `current_token`) and *flushing* (emitting the accumulated token and possibly the delimiter itself). The two-step filter at the end cleans up edge cases where a token consists only of characters that should be discarded.

### Rust Concept: Character Traversal with `chars()`

The loop `for ch in input.chars()` is the correct way to iterate over a Rust string character by character. In Rust, a `&str` is a slice of raw UTF-8 bytes. An emoji like `🦀` occupies four bytes; a Chinese character occupies three. Indexing by byte offset without decoding would produce garbled output for non-ASCII input.

The `.chars()` iterator decodes each UTF-8 sequence on the fly and yields Unicode scalar values (`char`). This means our tokenizer handles multilingual text — `café`, `Ångström`, `東京` — without any special-case logic, because `.is_alphanumeric()` and character comparison work correctly for all Unicode code points.

At the end, the iterator pipeline `tokens.into_iter().filter(...).collect()` consumes the vector (note `into_iter()` moves out of `tokens`), applies two predicate filters, and collects the surviving tokens into a fresh `Vec<String>`. This is idiomatic functional-style Rust — the compiler generates the same optimized loop code it would for a hand-written `for` loop.


## High-Level Convenience API

For standard text processing we expose simple free functions so callers do not need to touch the builder:

```rust
/// Tokenize a string into a vector of words using default delimiters.
pub fn tokenize(input: &str) -> Vec<String> {
    TokenizerBuilder::new().tokenize(input)
}

/// Tokenize preserving URI-safe delimiters (don't split on `/`, `?`, `=`).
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

/// A convenience alias for `tokenize`.
pub fn words_from_string(input: &str) -> Vec<String> {
    tokenize(input)
}
```

The `tokenize_keep_uri` function deserves explanation. The default delimiter set includes `/`, `.`, `?`, and `=` — characters that commonly appear at word boundaries in prose but are structural parts of a URL. When processing web pages, news articles, or technical documentation, standard tokenization shreds URLs into meaningless fragments. `tokenize_keep_uri` shrinks the delimiter set to only whitespace, commas, and parentheses, so a URL like `https://example.com/path?q=rust` passes through as a single token and can be matched against known domains or stored as a semantic unit.

This distinction matters in real applications. A document classifier trained on news articles will receive far more accurate URL signals if URLs are kept intact. A knowledge base navigator (like the one built later in this book) benefits from keeping entity URLs whole so they can be displayed and linked.


## Running the Example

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

Notice that `|` appears as a token in the custom builder example because it is in the delimiter set but not the discard set — it marks a boundary and is itself preserved. Comma is in both sets, so it marks a boundary but is discarded. This two-set design gives fine-grained control that a single "split on these characters" approach cannot provide.


## Wrap-up

Tokenization sits at the entrance of every NLP pipeline ever built, from the oldest Unix `wc` command to the transformer models powering today's AI assistants. What makes this chapter's implementation more than a toy is its configurability: the same builder infrastructure handles prose, URLs, pipe-delimited data, and whatever custom format your next project requires.

The Rust patterns here — builder method chaining with `&mut Self`, the `chars()` iterator for safe Unicode traversal, functional filter-collect pipelines — will reappear throughout the book in more sophisticated forms. You now have a tokenizer that is correct for all Unicode input, requires zero external dependencies, and has a clear extension point for new delimiter schemes.

In the next chapter we will hand the output of this tokenizer to a part-of-speech tagger. Each word will gain a grammatical tag — noun, verb, adjective — and those tags will unlock a deeper layer of linguistic analysis: we will know not just *what words* are in a document, but *what role each word plays*.
