# Foundation: String Utilities

Every text-processing and AI application begins with the same unglamorous task: cleaning up raw strings. URLs from a web crawler, lines from a log file, entity names scraped from Wikipedia — all of them arrive with irregular capitalization, embedded punctuation, protocol prefixes, and other noise that must be stripped before any meaningful analysis can begin. In Common Lisp, these helpers live in a `myutils` library that has accompanied the author's AI projects for decades. Here we port them to Rust and use them as our first encounter with the language's distinct approach to string representation.

Building this foundation first is deliberate: every later chapter in this book — tokenization, part-of-speech tagging, entity recognition, SPARQL queries — calls functions from or follows patterns established here.

The source code for this chapter is in the **stringutils** crate.


## Why String Handling in Rust Feels Different

If you are coming from Python, Java, or Common Lisp, Rust's string handling will feel surprisingly strict at first. The reason is Rust's ownership model: the language tracks, at compile time, who owns each piece of heap-allocated data and who merely borrows a view of it. Strings are heap-allocated, so they participate in this ownership story.

Rust has two string types that you will use constantly:

- **`&str` (string slice)**: An immutable reference to a sequence of UTF-8 bytes stored somewhere — the stack, the heap, or the binary itself as a compile-time constant. It does not own the data. Think of it as a pointer plus a length into an existing string.
- **`String`**: An owned, heap-allocated, growable UTF-8 string. It controls its own allocation and drops the memory when it goes out of scope.

The practical rule is simple:

> Use `&str` for function **parameters** (maximum flexibility, zero copies). Use `String` for function **return values** that construct new text (the caller needs to own something).

A function that accepts `&str` works with string literals, slices of `String` values, and any other string-like reference — all without copying the bytes. Rust's automatic *deref coercion* lets you pass a `&String` where a `&str` is expected.

### Rust Strings are UTF-8 — Not Arrays of `char`

In Java, a `String` is internally an array of 16-bit `char` values (UTF-16). In Python, strings are sequences of Unicode code points. Rust's strings are raw **UTF-8 bytes**. A single Unicode code point can occupy one to four bytes, so you cannot safely index a Rust `&str` by byte position without risk of landing in the middle of a character.

This is why we use `.chars()` (an iterator over decoded Unicode code points) rather than byte indexing whenever we want to navigate characters. Our `trim_punctuation` function below collects into `Vec<char>` precisely for this reason.


## Crate Dependencies

The **stringutils** crate has no external dependencies in its `Cargo.toml`. It is a pure, zero-dependency utility library, though we include `tempfile` as a dev-dependency to facilitate file-read testing without cluttering the project filesystem:

```toml
[package]
name = "stringutils"
version = "0.1.0"
edition = "2021"

[dev-dependencies]
tempfile = "3"
```


## Core API Implementation

Let us walk through the five utility functions defined in `src/lib.rs`.

### 1. Substring Replacement

Replacing all occurrences of one substring with another is a fundamental string operation. In Common Lisp this is `(replace-all string part replacement)`. In Rust, the standard library's `str::replace` method already does this; we wrap it for API consistency across the library:

```rust
/// Replace all occurrences of `old` with `new_str` in `s`.
pub fn replace_all(s: &str, old: &str, new_str: &str) -> String {
    s.replace(old, new_str)
}
```

`str::replace` allocates a fresh `String` on the heap and copies the modified content into it. Our wrapper takes `&str` parameters (borrows from the caller, no copy) and returns an owned `String` (the caller takes ownership of the new allocation). This is the canonical `&str` → `String` pattern.

### 2. Reading a File to a String

Slurping an entire file into memory is common in batch text-processing pipelines. In Common Lisp this is `(file-to-string filename)`. In Rust, the standard library provides `fs::read_to_string`:

```rust
use std::fs;
use std::io;

/// Read the entire contents of a file into a `String`.
pub fn file_to_string(path: &str) -> io::Result<String> {
```

#### Rust Concept: `Result<T, E>` Instead of Exceptions

Where Java or Python would throw a checked or unchecked exception, Rust functions that might fail return a `Result<T, E>`:

```rust
pub enum Result<T, E> {
    Ok(T),
    Err(E),
}
```

`io::Result<String>` is shorthand for `Result<String, std::io::Error>`. The caller cannot access the inner `String` without explicitly handling the `Err` case — the compiler will reject code that silently discards a potential error. This forces robust error handling at compile time rather than discovering missing error paths in production.

### 3. Converting URIs to Safe Identifiers

When processing data from knowledge graphs or web scrapers, we often encounter raw URIs like `https://en.wikipedia.org/wiki/Rust_(programming_language)`. Before using such a URI as a node name in a graph or a key in a map, we need to sanitize it into a string that contains only safe identifier characters. This function is used extensively in the SPARQL and entity-recognition chapters later in the book:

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

We convert the `&str` slice to an owned `String` with `.to_string()` on the first line, then modify it in place with successive `.replace` calls. Each call allocates a new `String` and drops the previous one — not the most efficient approach for a hot path, but clear and correct for a utility function called on modest input sizes.

### 4. Matching Candidates

Checking whether a string contains any one of a list of candidate substrings is useful for rule-based classification. In our entity-recognition and categorization chapters, we call this pattern to check if a line of text matches any keyword from a domain vocabulary:

```rust
/// Check if `s` contains any of the given substrings.
pub fn contains_any(s: &str, candidates: &[&str]) -> bool {
    candidates.iter().any(|c| s.contains(c))
}
```

The `&[&str]` parameter type is a slice of string-slice references — a borrowed view of a contiguous sequence of borrowed strings. It accepts any array, `Vec<&str>`, or slice without allocation. `.iter()` yields shared references to each element, and `.any()` short-circuits on the first true result, avoiding unnecessary comparisons.

### 5. Trimming Punctuation

When tokenizing text, we need to strip leading and trailing punctuation while preserving interior characters like hyphens in compound words (`self-driving`) or apostrophes in contractions (`don't`). The standard `.trim()` only strips whitespace. Here we build a character-level trim:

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

We collect `.chars()` into a `Vec<char>` to get random-access indexing over Unicode code points. `.position()` scans from the left for the first alphanumeric code point; `.rposition()` scans from the right. The slice `chars[start..end]` captures only the inner portion, and `.iter().collect()` reassembles it into a `String`. The `.map(|i| i + 1)` on the right position converts a zero-based code-point index into an exclusive end index for the slice.

Collecting to `Vec<char>` is the right choice here because UTF-8 byte offsets do not correspond to code-point offsets for non-ASCII characters. A string like `"«bonjour»"` has byte indices that differ from its character indices; going through `Vec<char>` keeps the logic correct for all Unicode input.


## Running the Example

The example program (`examples/example.rs`) exercises all five utility functions:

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

This might look like a humble set of utilities, but consider what you have just done: you have built the foundational layer of a complete NLP pipeline in a language that eliminates entire classes of bugs at compile time. The `trim_punctuation` function will work correctly on every Unicode script — Arabic, Chinese, emoji — without you writing a single special case, because `.is_alphanumeric()` is Unicode-aware. The `file_to_string` wrapper makes it impossible to use a file's contents without acknowledging that the file might not exist. The `node_name_from_uri` function will safely canonicalize URIs from knowledge graphs we have not even queried yet.

These five functions will be invoked silently by the tokenizer in the next chapter, called explicitly in the SPARQL client later in the book, and they embody a design philosophy you will see throughout Rust AI code: state the invariants clearly, enforce them at the type level, and let the compiler check your work so you can focus on building the interesting parts.

The interesting parts start now.
