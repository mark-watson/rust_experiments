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
| `IN` | Preposition | "by", "in", "of" |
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
```

Notice the type `HashMap<&'static str, &'static str>`. The words and tags in the map are *slices of `LEXICON_DATA` itself*: `split_once` and `split_whitespace` return `&str` views into the embedded text rather than copies, and because `LEXICON_DATA` lives for the whole program (`'static`), so do those views. Building a 90,000-entry map therefore copies no string data at all. A `HashMap<String, String>` would work too, but would allocate two new strings per line.

`LEXICON.get_or_init(closure)` is the key operation. The first thread to call this method runs the closure, builds the `HashMap`, and stores it inside the `OnceLock`. Every subsequent call — from any thread — receives an immutable reference to the already-built map without running the closure again. The `OnceLock` guarantees this is atomic and race-free.

The `&'static HashMap<&'static str, &'static str>` return type tells callers they are receiving a reference to data that will live forever — they can store it, pass it around, and use it from multiple threads without any synchronization overhead after initialization.


## The Tagging and Rule Algorithm

The tagger uses a two-step algorithm. First, it looks up each word in the lexicon — trying the exact case, then the lowercased form. If the word is not found at all, it defaults to `"NN"` (singular noun), which is the most common tag across English text. Second, it applies eight Brill-style rules that correct the most frequent baseline errors by examining word suffixes and neighboring tags:

```rust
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
```

The working variable `tag` has type `&str`, not `String`. Every possible tag is either a lexicon entry (a `&'static str` slice of the embedded data) or a string literal like `"NN"` (also `&'static str`), so each rule can simply write `tag = "NN";` without allocating. The final `tag.to_string()` does allocate one owned string per word. There can also be temporary allocations inside `lookup` (for lowercase misses) and `is_number` (when commas are removed); it is the rule assignments and tag storage that stay allocation-free. The `matches!` macro is a compact way to compare against several values: `matches!(tag, "VBD" | "VBP" | "VB")` is `true` if `tag` equals any of the three.

The lookup step reads naturally as a chain on `Option`: try the lexicon (`lookup`), *or else* check whether the word is a bracket, *or* fall back to `"NN"`. Each step only runs if the previous one returned `None`.

Two rules deserve a note. Rule 2 asks `is_number`, which requires at least one digit and a successful `parse::<f64>()` (after removing thousands separators), so `"3.14"` and `"1,000"` become `CD` while abbreviations such as `"U.S."` and `"Mr."` keep their lexicon tag. The digit check matters because Rust's float parser also accepts words like `"inf"` and `"NaN"`. Rule 5 follows the original FastTag tagger: a common noun ending in `-al` ("tropical", "musical") is usually an adjective, `JJ`.

Each rule is a single `if` statement that reads like a linguistic description. Rule 1 captures the English pattern that a determiner followed by a word that could be a verb is most likely nominal ("the book", "the run"). Rule 4 exploits the highly regular English morphology of adverbs ending in `-ly`. Rules 7 and 8 handle the common case of regular plurals and gerunds that the lexicon may not cover for all words. These eight rules collectively fix the most frequent errors that a pure lexicon lookup produces.

The `previous_tag` variable carries state between iterations — it implements the contextual portion of the Brill framework where the tag of one word depends on the tag assigned to the previous word.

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
    // === Basic POS tagging ===
    println!("=== Basic POS tagging ===");
    let words = vec!["the", "cat", "ran", "quickly"];
    let tags = tag(&words);
    println!("Words: {words:?}");
    println!("Tags:  {tags:?}\n");

    // === tag_string convenience function ===
    println!("=== tag_string ===");
    let sentences = [
        "President Bush went to China",
        "The stock market crashed yesterday",
        "She is running very quickly",
        "The beautiful painting was created by Monet",
    ];

    for sentence in &sentences {
        let pairs = tag_string(sentence);
        let tagged: Vec<String> = pairs.iter().map(|(w, t)| format!("{w}/{t}")).collect();
        println!("{}", tagged.join(" "));
    }

    // === Demonstrating transformation rules ===
    // These words are NOT in the lexicon, so each starts out as the default
    // "NN" and one of the suffix rules corrects it.
    println!("\n=== Transformation rules (words not in the lexicon) ===");
    let examples = [
        ("photobombed", "Rule 3: -ed → VBN"),
        ("glitchily", "Rule 4: -ly → RB"),
        ("geospatial", "Rule 5: -al → JJ"),
        ("chatbots", "Rule 7: -s → NNS"),
        ("vlogging", "Rule 8: -ing → VBG"),
        ("3.14", "Rule 2: number → CD"),
    ];
    for (word, rule) in examples {
        let tags = tag(&[word]);
        println!("{word:<12} → {:<4} ({rule})", tags[0]);
    }

    println!("\nAll examples completed successfully!");
}
```

Run it using Cargo:

```bash
$ cargo run --example fasttag-example -p fasttag
=== Basic POS tagging ===
Words: ["the", "cat", "ran", "quickly"]
Tags:  ["DT", "NN", "VBD", "RB"]

=== tag_string ===
President/NNP Bush/NNP went/VBD to/TO China/NNP
The/DT stock/NN market/NN crashed/VBD yesterday/NN
She/PRP is/VBZ running/VBG very/RB quickly/RB
The/DT beautiful/JJ painting/VBG was/VBD created/VBN by/IN Monet/NNP

=== Transformation rules (words not in the lexicon) ===
photobombed  → VBN  (Rule 3: -ed → VBN)
glitchily    → RB   (Rule 4: -ly → RB)
geospatial   → JJ   (Rule 5: -al → JJ)
chatbots     → NNS  (Rule 7: -s → NNS)
vlogging     → VBG  (Rule 8: -ing → VBG)
3.14         → CD   (Rule 2: number → CD)

All examples completed successfully!
```

The first sentence correctly identifies "President", "Bush", and "China" as proper nouns. In the second, "crashed" is found in the lexicon as `VBD` (past tense), so no rule needs to fire. In the last sentence, the lexicon's first tag for "painting" is `NN`, so Rule 8 turns it into a gerund (`VBG`), while "created" is looked up directly as `VBN`.

The rule demonstrations deliberately use words that are *not* in the lexicon. Common words such as "cats" already have the right tag there, and "quickly" is also tagged `RB`; Rule 4 still fires on its suffix and assigns `RB` again. Each demonstration word starts as the default `NN`, and the suffix rules correct it: "photobombed" becomes a past participle, "glitchily" an adverb, "geospatial" an adjective, "chatbots" a plural noun, and "vlogging" a gerund. "3.14" is recognized as a number by Rule 2.


## Wrap-up

Brill's central contribution was showing that a small, human-readable ruleset could match the accuracy of statistical models trained on hundreds of megabytes of annotated text — and that the rules could be learned automatically from data using a simple iterative training procedure. Modern neural POS taggers achieve 97.8%–98.5% accuracy on standard benchmarks; our rule-based system will be lower, but it requires zero training data, zero external dependencies, and zero GPU. For the entity recognition and categorization tasks in the next chapters, the accuracy is more than sufficient.

The Rust machinery powering this chapter — `include_str!` for compile-time data embedding, `OnceLock` for thread-safe lazy initialization, simple `if`-based rule application — is a model of clarity. The rules are transparent: you can read them, understand why each one exists, and add new ones without touching any other part of the code. That transparency is a virtue that statistical models gave up in the 1990s in exchange for higher accuracy. Both approaches are still used in production today, often together: a neural backbone does most of the work, and hand-crafted rules handle the edge cases that training data cannot capture.

In the next chapter, those POS tags become the engine of an entity recognizer. The knowledge that "Bush" is a proper noun and "China" is too is exactly the signal we need to decide whether to call them people or places.
