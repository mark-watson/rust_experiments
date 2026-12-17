# stringutils

String utility functions ported from the Common Lisp `myutils` library.

## Rust Concepts Covered

| Concept | Where |
|---------|-------|
| `&str` vs `String` | All functions demonstrate borrowing vs ownership |
| `Result<T, E>` | `file_to_string` returns `io::Result<String>` |
| Pattern matching | The `match` on characters in `node_name_from_uri` |
| `#[cfg(test)]` modules | Inline unit tests |
| UTF-8 character iteration | `node_name_from_uri` walks `.chars()` |
| Doc comments (`///`) | Every public function has documentation |

## API

| Function | Description |
|----------|-------------|
| `replace_all(s, old, new)` | Replace all occurrences of a substring |
| `file_to_string(path)` | Read entire file into a `String` |
| `node_name_from_uri(uri)` | Convert URI to safe node name |
| `contains_any(s, candidates)` | Check if string contains any of the candidates |
| `trim_punctuation(s)` | Trim leading/trailing non-alphanumeric characters |

## Build & Test

```bash
cargo test -p stringutils
```

## Example

```rust
use stringutils::{replace_all, node_name_from_uri};

let result = replace_all("hello world", "world", "Rust");
assert_eq!(result, "hello Rust");

let name = node_name_from_uri("https://example.com/page");
assert_eq!(name, "example_com_page");
```

Run the full example:

```bash
cargo run --example stringutils-example
```

## Source

Ported from [loving-common-lisp/src/myutils](https://github.com/mark-watson/loving-common-lisp).

## License

Copyright Mark Watson. Apache 2 License.
