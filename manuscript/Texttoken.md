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
- **`discard`**: Characters that should never become tokens themselves. A space is the canonical discard character — it ends a token but is not emitted as its own token. Discard characters are also trimmed from the start and end of every token, which is how `'hello'` (in quotes) becomes `hello`.

Notice that the apostrophe is in the discard set but *not* in the delimiter set. That means an apostrophe never splits a word, so contractions like `don't` and `I'm` stay whole, but quote marks around a word are still stripped.

We initialize with sensible defaults:

```rust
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
```

The algorithm is a single-pass character scanner with two modes: *accumulating* (appending characters to `current_token`) and *flushing* (emitting the accumulated token and possibly the delimiter itself). The small helper `push_token` does the flushing: it trims discard characters from both ends of the token and only keeps the result if something is left. Putting that logic in one helper means the "end of a word" case inside the loop and the "last word in the input" case after the loop cannot drift apart.

Note the parameter types in `push_token`: `tokens: &mut Vec<String>` is a *mutable borrow*, so the helper can push onto the caller's vector without taking ownership of it, while `token: &str` is a read-only borrow of the word being built.

### Rust Concept: Character Traversal with `chars()`

The loop `for ch in input.chars()` is the correct way to iterate over a Rust string character by character. In Rust, a `&str` is a slice of raw UTF-8 bytes. An emoji like `🦀` occupies four bytes; a Chinese character occupies three. Indexing by byte offset without decoding would produce garbled output for non-ASCII input.

The `.chars()` iterator decodes each UTF-8 sequence on the fly and yields Unicode scalar values (`char`). This means our tokenizer preserves multilingual text — `café`, `Ångström`, `東京` — without any special-case logic: delimiter membership is checked on decoded characters, not bytes. The default delimiter set is limited to ASCII punctuation and whitespace. Non-ASCII punctuation is preserved inside a token unless you add it to the configured delimiter set.

The delimiter and discard sets are stored as `Vec<char>` and checked with `.contains(&ch)`. A linear scan sounds slow, but with fewer than twenty characters in each set it is as fast as a `HashSet` lookup and simpler to read.


## High-Level Convenience API

For standard text processing we expose simple free functions so callers do not need to touch the builder:

```rust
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
```

The `tokenize_keep_uri` function deserves explanation. The default delimiter set includes `/`, `.`, `?`, and `:` — characters that commonly appear at word boundaries in prose but are structural parts of a URL. When processing web pages, news articles, or technical documentation, standard tokenization shreds URLs into meaningless fragments. `tokenize_keep_uri` shrinks the delimiter set to only whitespace, commas, semicolons, and parentheses, so a URL like `https://example.com/path?q=rust` passes through as a single token and can be matched against known domains or stored as a semantic unit. Sentence punctuation such as `.` and `?` is in its discard set, so it is still trimmed from the *ends* of tokens (`today.` becomes `today`) while the `.` and `?` inside the URL are kept.

This distinction matters in real applications. A document classifier trained on news articles will receive far more accurate URL signals if URLs are kept intact. A knowledge base navigator (like the one built later in this book) benefits from keeping entity URLs whole so they can be displayed and linked.


## Running the Example

```rust
use texttoken::{tokenize, tokenize_keep_uri, words_from_string, TokenizerBuilder};

fn main() {
    // === Basic tokenization ===
    println!("=== Basic tokenization ===");
    let text = "The cat sat on the mat. It was a sunny day!";
    let tokens = tokenize(text);
    println!("Input:  \"{text}\"");
    println!("Tokens: {tokens:?}\n");

    // === Punctuation handling ===
    println!("=== Punctuation handling ===");
    let text = "Hello, world! How are you? I'm fine (thanks).";
    let tokens = tokenize(text);
    println!("Input:  \"{text}\"");
    println!("Tokens: {tokens:?}\n");

    // === Unicode support ===
    println!("=== Unicode support ===");
    let text = "café résumé naïve";
    let tokens = tokenize(text);
    println!("Input:  \"{text}\"");
    println!("Tokens: {tokens:?}\n");

    // === URI-preserving tokenization ===
    println!("=== URI-preserving tokenization ===");
    let text = "Visit https://example.com/path?q=rust today.";
    let tokens = tokenize_keep_uri(text);
    println!("Input:  \"{text}\"");
    println!("Tokens: {tokens:?}\n");

    // === words_from_string ===
    println!("=== words_from_string ===");
    let text = "President Bush went to China.";
    let words = words_from_string(text);
    println!("Input: \"{text}\"");
    println!("Words: {words:?}\n");

    // === Custom builder ===
    println!("=== Custom TokenizerBuilder ===");
    let tokens = TokenizerBuilder::new()
        .delimiters(&[' ', '|', ','])
        .discard(&[' ', ','])
        .tokenize("one|two,three four");
    println!("Input:  \"one|two,three four\"");
    println!("Tokens: {tokens:?}");

    println!("\nAll examples completed successfully!");
}
```

Run it using Cargo:

```bash
$ cargo run --example texttoken-example -p texttoken
=== Basic tokenization ===
Input:  "The cat sat on the mat. It was a sunny day!"
Tokens: ["The", "cat", "sat", "on", "the", "mat", "It", "was", "a", "sunny", "day"]

=== Punctuation handling ===
Input:  "Hello, world! How are you? I'm fine (thanks)."
Tokens: ["Hello", "world", "How", "are", "you", "I'm", "fine", "(", "thanks", ")"]

=== Unicode support ===
Input:  "café résumé naïve"
Tokens: ["café", "résumé", "naïve"]

=== URI-preserving tokenization ===
Input:  "Visit https://example.com/path?q=rust today."
Tokens: ["Visit", "https://example.com/path?q=rust", "today"]

=== words_from_string ===
Input: "President Bush went to China."
Words: ["President", "Bush", "went", "to", "China"]

=== Custom TokenizerBuilder ===
Input:  "one|two,three four"
Tokens: ["one", "|", "two", "three", "four"]

All examples completed successfully!
```

Notice that `|` appears as a token in the custom builder example because it is in the delimiter set but not the discard set — it marks a boundary and is itself preserved. Comma is in both sets, so it marks a boundary but is discarded. This two-set design gives fine-grained control that a single "split on these characters" approach cannot provide.


## Wrap-up

Tokenization sits at the entrance of every NLP pipeline ever built, from the oldest Unix `wc` command to the transformer models powering today's AI assistants. What makes this chapter's implementation more than a toy is its configurability: the same builder infrastructure handles prose, URLs, pipe-delimited data, and whatever custom format your next project requires.

The Rust patterns here — builder method chaining with `&mut Self`, the `chars()` iterator for UTF-8-safe traversal, and explicit configuration slices — will reappear throughout the book in more sophisticated forms. You now have a tokenizer that is UTF-8-safe for all input and handles the punctuation configured in its delimiter sets, requires zero external dependencies, and has a clear extension point for new delimiter schemes.

In the next chapter we will hand the output of this tokenizer to a part-of-speech tagger. Each word will gain a grammatical tag — noun, verb, adjective — and those tags will unlock a deeper layer of linguistic analysis: we will know not just *what words* are in a document, but *what role each word plays*.
