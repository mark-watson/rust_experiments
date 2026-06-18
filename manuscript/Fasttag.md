# NLP: Part-of-Speech Tagging

Once we have broken a document into tokens, we can analyze the grammatical structure by assigning a Part-of-Speech (POS) tag (such as noun, verb, adjective, or adverb) to each word. In this chapter, we build a rule-based POS tagger based on the Brill tagger algorithm.

This project is ported from the Common Lisp `fasttag` library. It reads a word lexicon at compile time and evaluates each token against a series of suffix and contextual transformation rules.

The source code for this chapter is in the **fasttag** crate.


## Crate Dependencies

The **fasttag** crate does not have any external dependencies in its `Cargo.toml`. It is written entirely using the standard library.

```toml
[package]
name = "fasttag"
version = "0.1.0"
edition = "2021"
```


## Embedded Lexicons and Compile-Time Assets

A common challenge in NLP applications is locating and reading configuration or data files (like lexicons or classification tables) at runtime. If the application is compiled and run from a different directory, it may fail to find its data.

Rust solves this beautifully with the `include_str!` macro:

```rust
static LEXICON_DATA: &str = include_str!("../data/lexicon.tsv");
```

### Rust Concept: `include_str!`

The `include_str!` macro reads a file at **compile time** and integrates its contents directly as a static string literal (`&'static str`) inside the compiled binary. When the user runs your program, no runtime file read takes place. This makes distribution simple, as the compiled binary is completely self-contained.


## Lazy Initialization with `OnceLock`

Parsing a large embedded lexicon into an in-memory `HashMap` is expensive. We do not want to parse the TSV data when the library is loaded if the caller never calls the `tag` function. Conversely, if they call `tag` multiple times, we only want to parse the lexicon once.

We use the standard library's `OnceLock` type to handle thread-safe, lazy initialization:

```rust
use std::collections::HashMap;
use std::sync::OnceLock;

static LEXICON: OnceLock<HashMap<String, String>> = OnceLock::new();

fn get_lexicon() -> &'static HashMap<String, String> {
    LEXICON.get_or_init(|| {
        let mut map = HashMap::new();
        for line in LEXICON_DATA.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some((word, tags)) = line.split_once('\t') {
                if let Some(first_tag) = tags.split_whitespace().next() {
                    map.insert(word.to_string(), first_tag.to_string());
                }
            }
        }
        map
    })
}
```

The first call to `get_lexicon()` invokes the closure passed to `get_or_init`, parsing the TSV data and storing the `HashMap` in the lock. Subsequent calls skip the closure and return an immutable reference to the initialized map. This is completely thread-safe and zero-cost after initialization.


## The Tagging and Rule Algorithm

The tagger uses a simple two-step algorithm. First, it looks up the word in the lexicon. If the word is not found, it defaults to `"NN"` (Noun). Second, it applies eight Brill-style rules to adjust the tag based on the word's suffix or the surrounding words:

```rust
pub fn tag(words: &[&str]) -> Vec<String> {
    let lexicon = get_lexicon();
    let len = words.len();
    let mut tags: Vec<String> = Vec::with_capacity(len);

    let mut last_tag = String::new();

    for (k, word) in words.iter().enumerate() {
        let lcw = word.to_lowercase();

        // Lexicon lookup: try exact case first, then lowercase
        let mut r = lexicon
            .get(*word)
            .or_else(|| lexicon.get(&lcw))
            .cloned();

        // Bracket/paren handling
        if r.is_none() && matches!(*word, "(" | ")" | "[" | "]" | "{" | "}") {
            r = Some(word.to_string());
        }

        // Default to "NN" if not found
        let mut tag = r.unwrap_or_else(|| "NN".to_string());

        // --- Contextual & Suffix Rules ---

        // Rule 1: DT (determiner) followed by VBD/VBP/VB (verb) → change verb to NN
        if last_tag == "DT" && (tag == "VBD" || tag == "VBP" || tag == "VB") {
            tag = "NN".to_string();
        }

        // Rule 2: Number detection — word contains "." and len > 1 (e.g. 3.14) → CD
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

        // Rule 6: Noun preceded by auxiliary "would" → verb VB
        if tag.starts_with("NN") && k > 0 && words[k - 1].to_lowercase() == "would" {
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
```

We also provide a convenience function `tag_string` that tokenizes a sentence by whitespace and zips the results:

```rust
pub fn tag_string(input: &str) -> Vec<(String, String)> {
    let words: Vec<&str> = input.split_whitespace().collect();
    let tags = tag(&words);
    words
        .into_iter()
        .zip(tags)
        .map(|(w, t)| (w.to_string(), t))
        .collect()
}
```


## Running the Example

The example program (`examples/example.rs`) shows basic POS tagging and displays the rules in action:

```rust
use fasttag::{tag, tag_string};

fn main() {
    // === tag_string convenience function ===
    println!("=== tag_string ===");
    let sentences = [
        "President Bush went to China",
        "The stock market crashed yesterday",
        "She is running very quickly",
    ];

    for sentence in &sentences {
        let pairs = tag_string(sentence);
        let tagged: Vec<String> = pairs.iter().map(|(w, t)| format!("{w}/{t}")).collect();
        println!("{}", tagged.join(" "));
    }

    // === Demonstrating transformation rules ===
    println!("\n=== Transformation rules ===");
    let words = ["quickly", "cats", "running", "3.14"];
    let tags = tag(&words);
    for (w, t) in words.iter().zip(tags.iter()) {
        println!("  {:<8} → {}", w, t);
    }
}
```

Run it using Cargo:

```bash
$ cargo run --example example -p fasttag
=== tag_string ===
President/NNP Bush/NNP went/VBD to/TO China/NNP
The/DT stock/NN market/NN crashed/VBN yesterday/NN
She/PRP is/VBZ running/VBG very/RB quickly/RB

=== Transformation rules ===
  quickly  → RB
  cats     → NNS
  running  → VBG
  3.14     → CD
```


## Wrap-up

The **fasttag** crate illustrates:

- Embedding assets at compile time using `include_str!` to create self-contained binaries.
- Implementing thread-safe lazy initialization using `OnceLock`.
- Writing rule-based systems using simple control flow statements and string predicates.

In the next chapter, we will build a dictionary-based Named Entity Recognition (NER) system that uses similar sliding window techniques to extract names, locations, and organizations.
