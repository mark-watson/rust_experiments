# Foundation: String Utilities

Before diving into natural language processing and complex machine learning pipelines, we need to establish basic utility functions. String manipulation in Rust presents a unique set of design patterns compared to garbage-collected languages like Common Lisp or Java.

In this chapter, we explore a library of basic string utilities. This project is ported from the Common Lisp `myutils` library, which provides simple helper functions for replacing substrings, reading files, cleaning text, and parsing URIs.

The source code for this chapter is in the **stringutils** crate.


## Crate Dependencies

The **stringutils** crate has no external dependencies in its `Cargo.toml`. It is a pure, zero-dependency utility library, though we do include `tempfile` as a dev-dependency to facilitate testing file operations:

```toml
[package]
name = "stringutils"
version = "0.1.0"
edition = "2021"

[dev-dependencies]
tempfile = "3"
```


## Understanding `&str` vs `String`

One of the first hurdles when learning Rust is understanding the difference between the two main string types:

- **`&str` (String Slice)**: An immutable reference to a sequence of UTF-8 bytes stored somewhere in memory (on the stack, heap, or embedded in the compiled binary as a static literal). It does not own the underlying data.
- **`String`**: An owned, growable, UTF-8 encoded string allocated on the heap. It owns its data, can be modified, and handles its own allocation and deallocation.

Our library utilizes `&str` for function parameters to maximize flexibility. Any function that accepts a `&str` can also accept a `&String` via deref coercion, but the reverse is not true. We return `String` for functions that construct new text, as the returned value needs to own its heap allocation.


## Core API Implementation

Let us walk through the five utility functions defined in `src/lib.rs`.

### 1. Substring Replacement

Replacing all occurrences of a substring is a basic requirement. In Common Lisp, this is written as `(replace-all string part replacement)`. In Rust, we wrap the standard library's `replace` method:

```rust
/// Replace all occurrences of `old` with `new_str` in `s`.
pub fn replace_all(s: &str, old: &str, new_str: &str) -> String {
    s.replace(old, new_str)
}
```

Because `replace` allocates a new `String` on the heap, our wrapper returns an owned `String`.

### 2. Reading a File to a String

In Common Lisp, we would write `(file-to-string filename)`. In Rust, we use the standard library's `fs::read_to_string` function:

```rust
use std::fs;
use std::io;

/// Read the entire contents of a file into a `String`.
pub fn file_to_string(path: &str) -> io::Result<String> {
    fs::read_to_string(path)
}
```

#### Rust Concept: `Result<T, E>`

Instead of throwing runtime exceptions, Rust uses the `Result` enum:

```rust
pub enum Result<T, E> {
    Ok(T),
    Err(E),
}
```

Here, `io::Result<String>` is an alias for `Result<String, std::io::Error>`. The caller must explicitly handle potential errors (like file not found or permission errors), ensuring safety at compile time.

### 3. Converting URIs to Safe Identifiers

When working with semantic web data or knowledge graphs, we often need to convert a URI (e.g., an Wikipedia article URL) into a safe string identifier for a node in a graph:

```rust
/// Convert a URI to a safe node name by stripping protocol prefixes
/// and replacing special characters with underscores.
pub fn node_name_from_uri(uri: &str) -> String {
    let mut result = uri.to_string();
    // Strip protocol prefixes
    for prefix in &["https://", "http://"] {
        result = result.replace(prefix, "");
    }
    // Replace special characters with underscores
    for ch in &["/", ".", " ", "-", "?", "="] {
        result = result.replace(ch, "_");
    }
    // Remove characters that should be dropped entirely
    for ch in &["(", ")", "<", ">", "'", "\""] {
        result = result.replace(ch, "");
    }
    result
}
```

This function demonstrates string chaining. We convert the `&str` slice to an owned `String` with `to_string()`, then repeatedly modify it in-place using `replace`.

### 4. Matching Candidates

Checking if a string contains any candidate substrings is useful for classification rules:

```rust
/// Check if `s` contains any of the given substrings.
pub fn contains_any(s: &str, candidates: &[&str]) -> bool {
    candidates.iter().any(|c| s.contains(c))
}
```

This function leverages Rust iterators. `candidates.iter()` yields an iterator, and `.any()` takes a closure that returns `true` if any candidate is found in `s`. This compiles down to highly optimized loop code.

### 5. Trimming Punctuation

When tokenizing text for natural language processing, we must strip leading and trailing punctuation while keeping interior hyphens or apostrophes:

```rust
/// Trim leading and trailing punctuation characters from a string.
pub fn trim_punctuation(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let start = chars
        .iter()
        .position(|c| c.is_alphanumeric())
        .unwrap_or(0);
    let end = chars
        .iter()
        .rposition(|c| c.is_alphanumeric())
        .map(|i| i + 1)
        .unwrap_or(0);
    if start >= end {
        return String::new();
    }
    chars[start..end].iter().collect()
}
```

This implementation collects the UTF-8 characters into a `Vec<char>`, finds the first and last alphanumeric positions using `.position()` and `.rposition()`, and collects the slice back into a `String`. Collecting to a vector of `char` avoids indexing issues with multibyte UTF-8 characters.


## Running the Example

The example program (`examples/example.rs`) exercises all these utility functions:

```rust
use stringutils::{contains_any, file_to_string, node_name_from_uri, replace_all, trim_punctuation};

fn main() {
    // === replace_all ===
    println!("=== replace_all ===");
    let result = replace_all("hello world, hello Rust", "hello", "greetings");
    println!("replace_all: {result}");

    // === node_name_from_uri ===
    println!("\n=== node_name_from_uri ===");
    let uris = [
        "https://en.wikipedia.org/wiki/Rust_(programming_language)",
        "http://example.com/path?key=value",
        "https://dbpedia.org/resource/Berlin",
    ];
    for uri in &uris {
        let name = node_name_from_uri(uri);
        println!("{uri}\n  → {name}");
    }

    // === contains_any ===
    println!("\n=== contains_any ===");
    let text = "The quick brown fox jumps over the lazy dog";
    println!("Text: \"{text}\"");
    println!("  contains [\"cat\", \"fox\"]: {}", contains_any(text, &["cat", "fox"]));
    println!("  contains [\"cat\", \"bird\"]: {}", contains_any(text, &["cat", "bird"]));

    // === trim_punctuation ===
    println!("\n=== trim_punctuation ===");
    let samples = ["...hello...", "(test)", "no-change", "<<quoted>>", "123!"];
    for s in &samples {
        println!("  \"{s}\" → \"{}\"", trim_punctuation(s));
    }

    // === file_to_string ===
    println!("\n=== file_to_string ===");
    match file_to_string("Cargo.toml") {
        Ok(content) => {
            let first_line = content.lines().next().unwrap_or("");
            println!("First line of Cargo.toml: {first_line}");
        }
        Err(e) => println!("Error reading file: {e}"),
    }
}
```

Run it using Cargo:

```bash
$ cargo run --example example -p stringutils
=== replace_all ===
replace_all: greetings world, greetings Rust

=== node_name_from_uri ===
https://en.wikipedia.org/wiki/Rust_(programming_language)
  → en_wikipedia_org_wiki_Rust_programming_language
http://example.com/path?key=value
  → example_com_path_key_value
https://dbpedia.org/resource/Berlin
  → dbpedia_org_resource_Berlin

=== contains_any ===
Text: "The quick brown fox jumps over the lazy dog"
  contains ["cat", "fox"]: true
  contains ["cat", "bird"]: false

=== trim_punctuation ===
  "...hello..." → "hello"
  "(test)" → "test"
  "no-change" → "no-change"
  "<<quoted>>" → "quoted"
  "123!" → "123"

=== file_to_string ===
First line of Cargo.toml: [package]
```


## Testing

Our test suite uses a temporary file helper via the `tempfile` crate to verify the file-reading utility without cluttering the project filesystem:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;

    #[test]
    fn test_file_to_string() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("test.txt");
        let content = "Hello, Rust!\nLine 2.";
        {
            let mut f = fs::File::create(&file_path).unwrap();
            f.write_all(content.as_bytes()).unwrap();
        }
        let got = file_to_string(file_path.to_str().unwrap()).unwrap();
        assert_eq!(got, content);
    }
}
```

Run the unit tests:

```bash
cargo test -p stringutils
```


## Wrap-up

The **stringutils** crate introduces you to the essentials of text handling in Rust:

- Using `&str` slices for read-only parameters and `String` for heap-allocated results.
- Working with `Result` types for error propagation instead of runtime exceptions.
- Iterating efficiently over characters without breaking multi-byte UTF-8 data.

With this foundation, we are ready to implement tokenizers and parsing logic for natural language processing.
