//! # stringutils
//!
//! String utility functions ported from Common Lisp `myutils` library.
//!
//! ## Rust Concepts Covered
//!
//! - **Ownership & borrowing**: `&str` vs `String`
//! - **`Result<T, E>`**: idiomatic error handling with `std::io::Error`
//! - **Pattern matching**: `match` expressions
//! - **Module system**: `#[cfg(test)]` inline test modules
//! - **Iterators**: `.chars()`, `.filter()`, `.collect()`
//!
//! ## Example
//!
//! ```rust
//! use stringutils::{replace_all, node_name_from_uri, trim_punctuation};
//!
//! let result = replace_all("hello world", "world", "Rust");
//! assert_eq!(result, "hello Rust");
//!
//! let name = node_name_from_uri("https://en.wikipedia.org/wiki/Rust");
//! assert_eq!(name, "en_wikipedia_org_wiki_Rust");
//! ```

use std::fs;
use std::io;

/// Replace all occurrences of `old` with `new_str` in `s`.
///
/// Equivalent to Common Lisp `(replace-all string part replacement)`.
///
/// # Examples
///
/// ```
/// assert_eq!(stringutils::replace_all("aaa", "a", "bb"), "bbbbbb");
/// ```
pub fn replace_all(s: &str, old: &str, new_str: &str) -> String {
    if old.is_empty() {
        return s.to_string();
    }
    s.replace(old, new_str)
}

/// Read the entire contents of a file into a `String`.
///
/// Equivalent to Common Lisp `(file-to-string filename)`.
///
/// # Errors
///
/// Returns `io::Error` if the file cannot be read.
pub fn file_to_string(path: impl AsRef<std::path::Path>) -> io::Result<String> {
    fs::read_to_string(path)
}

/// Convert a URI to a safe node name by stripping protocol prefixes
/// and replacing special characters with underscores.
///
/// Equivalent to Common Lisp `(node-name-from-uri uri)`.
///
/// # Examples
///
/// ```
/// let name = stringutils::node_name_from_uri(
///     "https://en.wikipedia.org/wiki/Rust_(programming_language)"
/// );
/// assert_eq!(name, "en_wikipedia_org_wiki_Rust_programming_language");
/// ```
pub fn node_name_from_uri(uri: &str) -> String {
    let stripped = uri
        .strip_prefix("https://")
        .or_else(|| uri.strip_prefix("http://"))
        .unwrap_or(uri);
    let mut out = String::with_capacity(stripped.len());
    for c in stripped.chars() {
        match c {
            '/' | '.' | ' ' | '-' | '?' | '=' | '&' | '#' | ':' => out.push('_'),
            '(' | ')' | '<' | '>' | '\'' | '"' => {}
            _ => out.push(c),
        }
    }
    out
}

/// Check if `s` contains any of the given substrings.
///
/// # Examples
///
/// ```
/// assert!(stringutils::contains_any("hello world", &["xyz", "world"]));
/// assert!(!stringutils::contains_any("hello world", &["xyz", "abc"]));
/// ```
pub fn contains_any(s: &str, candidates: &[&str]) -> bool {
    candidates.iter().any(|c| s.contains(c))
}

/// Trim leading and trailing punctuation characters from a string.
///
/// Keeps alphanumeric characters and hyphens in the interior of the string.
///
/// # Examples
///
/// ```
/// assert_eq!(stringutils::trim_punctuation("...hello..."), "hello");
/// assert_eq!(stringutils::trim_punctuation("(test)"), "test");
/// ```
pub fn trim_punctuation(s: &str) -> String {
    s.trim_matches(|c: char| !c.is_alphanumeric()).to_string()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_replace_all_simple() {
        assert_eq!(replace_all("hello world", "world", "Rust"), "hello Rust");
    }

    #[test]
    fn test_replace_all_multiple() {
        assert_eq!(replace_all("aaa", "a", "bb"), "bbbbbb");
    }

    #[test]
    fn test_replace_all_no_match() {
        assert_eq!(replace_all("hello", "xyz", "abc"), "hello");
    }

    #[test]
    fn test_replace_all_remove() {
        assert_eq!(replace_all("hello world", " world", ""), "hello");
    }

    #[test]
    fn test_file_to_string() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("test.txt");
        let content = "Hello, Rust!\nLine 2.";
        {
            let mut f = fs::File::create(&file_path).unwrap();
            f.write_all(content.as_bytes()).unwrap();
        }
        let got = file_to_string(&file_path).unwrap();
        assert_eq!(got, content);
    }

    #[test]
    fn test_file_to_string_nonexistent() {
        let result = file_to_string("/nonexistent/file.txt");
        assert!(result.is_err());
    }

    #[test]
    fn test_node_name_from_uri() {
        let tests = vec![
            (
                "https://en.wikipedia.org/wiki/Rust_(programming_language)",
                "en_wikipedia_org_wiki_Rust_programming_language",
            ),
            (
                "http://example.com/path?key=value",
                "example_com_path_key_value",
            ),
            ("http://example.com/my page", "example_com_my_page"),
        ];
        for (uri, expected) in tests {
            assert_eq!(node_name_from_uri(uri), expected, "URI: {uri}");
        }
    }

    #[test]
    fn test_contains_any_found() {
        assert!(contains_any("hello world", &["xyz", "world"]));
    }

    #[test]
    fn test_contains_any_not_found() {
        assert!(!contains_any("hello world", &["xyz", "abc"]));
    }

    #[test]
    fn test_replace_all_empty_pattern() {
        assert_eq!(replace_all("hello", "", "x"), "hello");
    }

    #[test]
    fn test_trim_punctuation_edge_cases() {
        assert_eq!(trim_punctuation(""), "");
        assert_eq!(trim_punctuation("..."), "");
        assert_eq!(trim_punctuation("a"), "a");
    }

    #[test]
    fn test_trim_punctuation() {
        let tests = vec![
            ("...hello...", "hello"),
            ("(test)", "test"),
            ("no-change", "no-change"),
            ("123!", "123"),
        ];
        for (input, expected) in tests {
            assert_eq!(trim_punctuation(input), expected, "input: {input}");
        }
    }
}
