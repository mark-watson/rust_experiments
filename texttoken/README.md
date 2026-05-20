# texttoken

Text tokenizer for NLP processing, ported from Common Lisp `myutils:tokenize-string`.

## Rust Concepts Covered

| Concept | Where |
|---------|-------|
| Iterators & combinators | `.chars()`, `.filter()`, `.collect()`, `.any()` |
| `Vec<String>` | Dynamic arrays of owned strings |
| Builder pattern | `TokenizerBuilder` with method chaining |
| `char` methods | `.is_alphanumeric()`, Unicode-aware character handling |
| Closures | Used with iterator methods throughout |
| `impl Default` | Default trait implementation for builder |

## API

| Function | Description |
|----------|-------------|
| `tokenize(input)` | Tokenize with default NLP delimiters |
| `tokenize_keep_uri(input)` | Tokenize but preserve URI structure |
| `words_from_string(input)` | Convenience alias for `tokenize` |
| `TokenizerBuilder::new()` | Create configurable tokenizer |

## Build & Test

```bash
cargo test -p texttoken
```

## Example

```rust
use texttoken::{tokenize, TokenizerBuilder};

// Simple tokenization
let tokens = tokenize("Hello, world! How are you?");
assert_eq!(tokens, vec!["Hello", "world", "How", "are", "you"]);

// Custom delimiters via builder
let tokens = TokenizerBuilder::new()
    .delimiters(&[' ', '|'])
    .discard(&[' '])
    .tokenize("one|two three");
```

Run the full example:

```bash
cargo run --example example
```

## Source

Ported from [loving-common-lisp/src/myutils](https://github.com/mark-watson/loving-common-lisp).

## License

Copyright Mark Watson. Apache 2 License.
