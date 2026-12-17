# texttoken

Text tokenizer for NLP processing, ported from Common Lisp `myutils:tokenize-string`.

## Rust Concepts Covered

| Concept | Where |
|---------|-------|
| Character iteration | A `for` loop over `.chars()` in `TokenizerBuilder::tokenize` |
| `Vec<String>` | Dynamic arrays of owned strings |
| Builder pattern | `TokenizerBuilder` with method chaining |
| `char` comparisons | Explicit delimiter and discard sets of `char` values |
| Builder configuration | `.delimiters()` and `.discard()` copy caller-provided slices |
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
cargo run --example texttoken-example
```

## Source

Ported from [loving-common-lisp/src/myutils](https://github.com/mark-watson/loving-common-lisp).

## License

Copyright Mark Watson. Apache 2 License.
