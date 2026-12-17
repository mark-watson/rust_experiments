# fasttag

A rule-based part-of-speech (POS) tagger ported from the Common Lisp `fasttag` library.

## Rust Concepts Covered

| Concept | Where |
|---------|-------|
| `include_str!` | Lexicon TSV embedded at compile time — no runtime file I/O |
| `std::sync::OnceLock` | Thread-safe lazy initialization of the lexicon HashMap |
| `HashMap<&'static str, &'static str>` | Fast word → POS tag lookup into embedded data |
| `match` / pattern matching | Rule application logic |
| String methods | `.starts_with()`, `.ends_with()`, `.to_lowercase()` |

## Algorithm

The tagger uses a two-step approach (Brill-style):

1. **Lexicon lookup** — Look up each word in a ~93K-entry lexicon
2. **Transformation rules** — Apply 8 rules to correct/refine tags:
   - DT + VBD/VBP/VB → NN (determiner followed by verb becomes noun)
   - Noun-like words with a digit and a valid float parse → CD (numbers)
   - Nouns ending in "ed" → VBN (past participle)
   - Words ending in "ly" → RB (adverb)
   - Nouns ending in "al" → JJ (adjective)
   - Nouns after "would" → VB (verb)
   - Singular nouns ending in "s" → NNS (plural)
   - Nouns ending in "ing" → VBG (gerund)

## API

| Function | Description |
|----------|-------------|
| `tag(words)` | Tag a slice of `&str` words → `Vec<String>` of POS tags |
| `tag_string(input)` | Tag a string → `Vec<(String, String)>` of (word, tag) pairs |

## Build & Test

```bash
cargo test -p fasttag
```

## Example

```rust
use fasttag::{tag, tag_string};

let tags = tag(&["the", "cat", "ran"]);
assert_eq!(tags, vec!["DT", "NN", "VBD"]);

let pairs = tag_string("President Bush went to China");
for (word, tag) in &pairs {
    println!("{word}/{tag}");
}
```

Run the full example:

```bash
cargo run --example fasttag-example
```

## Source

Ported from [loving-common-lisp/src/fasttag](https://github.com/mark-watson/loving-common-lisp).

## License

Copyright Mark Watson. Apache 2 License.
