# entities

Dictionary-based named entity recognition (NER), ported from Common Lisp `entities`.

## Rust Concepts Covered

| Concept | Where |
|---------|-------|
| Structs + `#[derive]` | `Entities` struct with Debug, Default, Clone |
| Enums + `Display` | `EntityType` with six variants |
| `HashMap<String, Vec<EntityType>>` | Multi-category entity lookup |
| `include_str!` | Six name-list files embedded at compile time |
| `OnceLock` | Thread-safe lazy initialization of entity dictionary |
| Iterator combinators | `.any()`, `.iter()`, `.push()` patterns |

## Algorithm

1. Load entity name lists (cities, companies, countries, people, products, universities)
2. Scan input text using sliding windows up to the longest dictionary entry (currently 8 words)
3. Check each phrase against the dictionary
4. Return an `Entities` struct with categorized matches

## API

| Function | Description |
|----------|-------------|
| `text_to_entities(text)` | NER on a string → `Entities` struct |
| `entities_from_words(words)` | NER on a pre-tokenized word slice |

## Build & Test

```bash
cargo test -p entities
```

## Example

```rust
use entities::text_to_entities;

let result = text_to_entities("Bill Clinton visited Germany");
for person in &result.people {
    println!("Person: {person}");
}
for country in &result.countries {
    println!("Country: {country}");
}
```

Run the full example:

```bash
cargo run --example entities-example
```

## Source

Ported from [loving-common-lisp/src/entities](https://github.com/mark-watson/loving-common-lisp).

## License

Copyright Mark Watson. Apache 2 License.
