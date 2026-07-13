# NLP: Part-of-Speech Tagging

Knowing the words in a document is only the beginning. To understand language, we need to know what grammatical role each word plays: is "book" a noun ("read a book") or a verb ("book a flight")? Is "fast" an adjective ("fast car") or an adverb ("drive fast")? **Part-of-Speech (POS) tagging** assigns a grammatical category to every word in a sentence, transforming a flat list of tokens into a structured representation of meaning.

POS tags are the foundation for higher-level NLP tasks. Noun phrases anchored by NNP tags are candidate named entities. Verb phrases anchored by VBD or VBP tags reveal what actions are being described. Adjective-noun sequences are candidate compound terms. Without POS information, entity recognition and text summarization have to rely on positional heuristics. With it, they can apply linguistically grounded rules.

In this chapter we implement a rule-based POS tagger based on the **Brill tagger** — one of the most influential algorithms in computational linguistics history. Eric Brill introduced this approach in his 1992 and 1994 papers as a way to achieve near-neural-level accuracy using a compact set of human-readable transformation rules. The insight was elegant: start with a lexicon lookup and a simple default, then apply a small collection of context-sensitive correction rules. Brill's original system, trained on the Wall Street Journal Penn Treebank, achieved over 97% accuracy with fewer than 300 rules. Our implementation captures the spirit of the Brill approach in eight hand-tuned rules that cover the most common errors in a lexicon-only baseline.

The source code for this chapter is in the **fasttag** crate.


## Penn Treebank Tag Set

Our tagger uses a subset of the Penn Treebank II POS tag set, the standard tag vocabulary for English NLP. Here are the tags you will encounter in this chapter's examples:

| Tag | Name | Example |
|-----|------|---------|
| `NN` | Singular noun | "dog", "freedom" |
| `NNS` | Plural noun | "dogs", "ideas" |
| `NNP` | Proper noun singular | "Berlin", "Google" |
| `VB` | Verb, base form | "run", "eat" |
| `VBD` | Verb, past tense | "ran", "crashed" |
| `VBG` | Verb, gerund/present participle | "running", "eating" |
| `VBN` | Verb, past participle | "run", "crashed" |
| `VBP` | Verb, non-3rd person present | "run", "eat" |
| `VBZ` | Verb, 3rd person present | "runs", "eats" |
| `RB` | Adverb | "quickly", "very" |
| `DT` | Determiner | "the", "a", "an" |
| `JJ` | Adjective | "large", "blue" |
| `PRP` | Personal pronoun | "he", "she", "they" |
| `TO` | "to" | "to" |
| `CD` | Cardinal number | "3.14", "42" |


## Crate Dependencies

The **fasttag** crate has no external dependencies. It is written entirely using the standard library:

```toml
[package]
name = "fasttag"
version = "0.1.0"
edition = "2021"
```


## Embedded Lexicons and Compile-Time Assets

A POS lexicon maps words to their most common part-of-speech tag. Our lexicon is a tab-separated file containing tens of thousands of English words, each paired with its canonical tag (and sometimes additional possible tags). Distributing this data alongside the binary poses a classic deployment challenge: if the binary is run from a different directory, runtime file reads will fail.

Rust solves this with the `include_str!` macro:

```rust
static LEXICON_DATA: &str = include_str!("../data/lexicon.tsv");
```

### Rust Concept: `include_str!`

The `include_str!` macro reads a file **at compile time** and embeds its contents as a `&'static str` — a string slice with a lifetime that lasts the entire duration of the program. The file's bytes become part of the compiled binary itself. When the user runs the program, no runtime file read takes place, no path resolution is required, and the binary is completely self-contained.

This pattern is ideal for fixed assets that are part of the program's logic — lexicons, grammar tables, stopword lists, country name files. The `'static` lifetime means you can safely reference this data from anywhere in the program without worrying about who owns it or how long it lives.


## Lazy Initialization with `OnceLock`

Parsing a large embedded lexicon into an in-memory `HashMap` during every function call would be wasteful. We want to parse it exactly once — on the first call — and reuse the result for all subsequent calls. We also need this to be thread-safe: if two threads call `tag` simultaneously on the first invocation, only one should do the parsing work and the other should wait.

`OnceLock` from the standard library provides exactly this guarantee:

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

`LEXICON.get_or_init(closure)` is the key operation. The first thread to call this method runs the closure, builds the `HashMap`, and stores it inside the `OnceLock`. Every subsequent call — from any thread — receives an immutable reference to the already-built map without running the closure again. The `OnceLock` guarantees this is atomic and race-free.

The `&'static HashMap<...>` return type tells callers they are receiving a reference to data that will live forever — they can store it, pass it around, and use it from multiple threads without any synchronization overhead after initialization.


## The Tagging and Rule Algorithm

The tagger uses a two-step algorithm. First, it looks up each word in the lexicon — trying the exact case, then the lowercased form. If the word is not found at all, it defaults to `"NN"` (singular noun), which is the most common tag across English text. Second, it applies eight Brill-style rules that correct the most frequent baseline errors by examining word suffixes and neighboring tags:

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

        // Bracket/paren handling — tag literally
        if r.is_none() && matches!(*word, "(" | ")" | "[" | "]" | "{" | "}") {
            r = Some(word.to_string());
        }

        // Default to "NN" if not found
        let mut tag = r.unwrap_or_else(|| "NN".to_string());

        // --- Eight Brill-style Transformation Rules ---

        // Rule 1: DT (determiner) followed by a verb form → reinterpret as NN
        // "the run" — "run" should be a noun, not a verb
        if last_tag == "DT" && (tag == "VBD" || tag == "VBP" || tag == "VB") {
            tag = "NN".to_string();
        }

        // Rule 2: Word containing "." with length > 1 → cardinal number (CD)
        // "3.14", "1,000.00" are numbers, not abbreviations
        if word.contains('.') && word.len() > 1 {
            tag = "CD".to_string();
        }

        // Rule 3: Noun ending in "ed" → past participle (VBN)
        // "crashed" tagged NN by the lexicon → VBN (was crashed)
        if tag.starts_with('N') && word.ends_with("ed") && word.len() > 2 {
            tag = "VBN".to_string();
        }

        // Rule 4: Word ending in "ly" → adverb (RB)
        // "quickly", "slowly", "completely" are almost always adverbs
        if word.ends_with("ly") && word.len() > 2 {
            tag = "RB".to_string();
        }

        // Rule 5: Noun ending in "al" → adverb (RB)
        // "musical", "thermal" as modifiers act adverbially
        if (tag == "NN" || tag == "NNS") && word.ends_with("al") && word.len() > 2 {
            tag = "RB".to_string();
        }

        // Rule 6: Noun preceded by "would" → verb base form (VB)
        // "would run" — "run" after modal should be VB
        if tag.starts_with("NN") && k > 0 && words[k - 1].to_lowercase() == "would" {
            tag = "VB".to_string();
        }

        // Rule 7: Singular noun ending in "s" → plural noun (NNS)
        // "cats", "dogs" not in lexicon → singular default → correct to plural
        if tag == "NN" && word.ends_with('s') && word.len() > 1 {
            tag = "NNS".to_string();
        }

        // Rule 8: Noun ending in "ing" → gerund (VBG)
        // "running", "eating" — action nominals become gerunds
        if tag.starts_with("NN") && word.ends_with("ing") && word.len() > 3 {
            tag = "VBG".to_string();
        }

        last_tag = tag.clone();
        tags.push(tag);
    }

    tags
}
```

Each rule is a single `if` statement that reads like a linguistic description. Rule 1 captures the English pattern that a determiner followed by a word that could be a verb is most likely nominal ("the book", "the run"). Rule 4 exploits the highly regular English morphology of adverbs ending in `-ly`. Rules 7 and 8 handle the common case of regular plurals and gerunds that the lexicon may not cover for all words. These eight rules collectively fix the most frequent errors that a pure lexicon lookup produces.

The `last_tag` variable carries state between iterations — it implements the contextual portion of the Brill framework where the tag of one word depends on the tag assigned to the previous word.

We also provide a convenience function that tokenizes a sentence by whitespace and zips words with their tags:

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

`.zip(tags)` pairs each word with its corresponding tag by position, producing a clean iterator of `(word, tag)` tuples that `.collect()` materializes into a `Vec`.


## Running the Example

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

The first sentence correctly identifies "President", "Bush", and "China" as proper nouns. The second applies Rule 3 to tag "crashed" as `VBN` (past participle) rather than the default noun the lexicon might suggest. "running" gets Rule 8 (gerund), "quickly" gets Rule 4 (adverb), and "3.14" gets Rule 2 (cardinal number).


## Wrap-up

Brill's central contribution was showing that a small, human-readable ruleset could match the accuracy of statistical models trained on hundreds of megabytes of annotated text — and that the rules could be learned automatically from data using a simple iterative training procedure. Modern neural POS taggers achieve 97.8%–98.5% accuracy on standard benchmarks; our rule-based system will be lower, but it requires zero training data, zero external dependencies, and zero GPU. For the entity recognition and categorization tasks in the next chapters, the accuracy is more than sufficient.

The Rust machinery powering this chapter — `include_str!` for compile-time data embedding, `OnceLock` for thread-safe lazy initialization, simple `if`-based rule application — is a model of clarity. The rules are transparent: you can read them, understand why each one exists, and add new ones without touching any other part of the code. That transparency is a virtue that statistical models gave up in the 1990s in exchange for higher accuracy. Both approaches are still used in production today, often together: a neural backbone does most of the work, and hand-crafted rules handle the edge cases that training data cannot capture.

In the next chapter, those POS tags become the engine of an entity recognizer. The knowledge that "Bush" is a proper noun and "China" is too is exactly the signal we need to decide whether to call them people or places.
