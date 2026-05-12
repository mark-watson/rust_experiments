//! # sparqlclient
//!
//! A SPARQL endpoint client for querying DBpedia and Wikidata,
//! ported from Common Lisp `sparql`.
//!
//! ## Rust Concepts Covered
//!
//! - **`reqwest`**: HTTP client library (blocking mode)
//! - **`serde_json`**: JSON parsing with `Value` type
//! - **`Result` error handling**: Custom error type with `thiserror`-style patterns
//! - **`urlencoding`**: URL-encoding SPARQL queries
//! - **`From` trait**: Error conversion for `?` operator
//!
//! ## Example
//!
//! ```rust,no_run
//! use sparqlclient::dbpedia_query;
//!
//! let results = dbpedia_query("SELECT ?s ?p WHERE { ?s ?p \"Steve Jobs\"@en } LIMIT 5")
//!     .expect("Query failed");
//! for row in &results {
//!     for (var, val) in row {
//!         println!("{var}: {val}");
//!     }
//! }
//! ```

use serde_json::Value;
use std::collections::HashMap;
use std::fmt;

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Errors that can occur during SPARQL queries.
///
/// # Rust Concept: Custom error types
///
/// Rust encourages defining custom error enums for each module.
/// Implementing `From<T>` for upstream error types enables the `?` operator.
#[derive(Debug)]
pub enum SparqlError {
    Http(reqwest::Error),
    Json(serde_json::Error),
    ParseError(String),
}

impl fmt::Display for SparqlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SparqlError::Http(e) => write!(f, "HTTP error: {e}"),
            SparqlError::Json(e) => write!(f, "JSON parse error: {e}"),
            SparqlError::ParseError(msg) => write!(f, "SPARQL parse error: {msg}"),
        }
    }
}

impl std::error::Error for SparqlError {}

/// # Rust Concept: `From` trait for `?` operator
///
/// Implementing `From<reqwest::Error>` for `SparqlError` allows using `?`
/// to automatically convert HTTP errors into our custom error type.
impl From<reqwest::Error> for SparqlError {
    fn from(err: reqwest::Error) -> Self {
        SparqlError::Http(err)
    }
}

impl From<serde_json::Error> for SparqlError {
    fn from(err: serde_json::Error) -> Self {
        SparqlError::Json(err)
    }
}

/// A row of SPARQL results: variable name → value.
pub type SparqlRow = HashMap<String, String>;

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Query the DBpedia SPARQL endpoint.
///
/// Returns a vector of result rows, each being a map of variable → value.
///
/// # Examples
///
/// ```rust,no_run
/// let results = sparqlclient::dbpedia_query(
///     "SELECT ?s ?p WHERE { ?s ?p \"Berlin\"@en } LIMIT 3"
/// ).unwrap();
/// ```
pub fn dbpedia_query(query: &str) -> Result<Vec<SparqlRow>, SparqlError> {
    let encoded = urlencoding::encode(query);
    let url = format!(
        "https://dbpedia.org/sparql?query={encoded}&format=json"
    );
    execute_sparql_get(&url)
}

/// Query the Wikidata SPARQL endpoint.
///
/// # Examples
///
/// ```rust,no_run
/// let results = sparqlclient::wikidata_query(
///     "SELECT ?s ?p WHERE { ?s ?p \"Bill Gates\"@en } LIMIT 3"
/// ).unwrap();
/// ```
pub fn wikidata_query(query: &str) -> Result<Vec<SparqlRow>, SparqlError> {
    let encoded = urlencoding::encode(query);
    let url = format!(
        "https://query.wikidata.org/bigdata/namespace/wdq/sparql?query={encoded}&format=json"
    );
    execute_sparql_get(&url)
}

/// Query a custom SPARQL endpoint (e.g., local Fuseki/Stardog).
///
/// # Arguments
///
/// - `endpoint`: Base URL of the SPARQL endpoint
/// - `query`: SPARQL query string
///
/// # Examples
///
/// ```rust,no_run
/// let results = sparqlclient::custom_query(
///     "http://localhost:3030/dataset/sparql",
///     "SELECT ?s ?p ?o WHERE { ?s ?p ?o } LIMIT 5"
/// ).unwrap();
/// ```
pub fn custom_query(endpoint: &str, query: &str) -> Result<Vec<SparqlRow>, SparqlError> {
    let encoded = urlencoding::encode(query);
    let url = format!("{endpoint}?query={encoded}&format=json");
    execute_sparql_get(&url)
}

// ---------------------------------------------------------------------------
// Internal
// ---------------------------------------------------------------------------

/// Execute a SPARQL GET request and parse the JSON response.
///
/// # Rust Concept: `reqwest` blocking client
///
/// `reqwest::blocking` provides a synchronous HTTP client.
/// For async code, you'd use `reqwest::Client` with `tokio`.
fn execute_sparql_get(url: &str) -> Result<Vec<SparqlRow>, SparqlError> {
    let client = reqwest::blocking::Client::builder()
        .user_agent("RustSparqlClient/0.1")
        .build()?;

    let response = client.get(url).send()?;
    let body = response.text()?;
    parse_sparql_json(&body)
}

/// Parse SPARQL JSON results format.
///
/// The standard format is:
/// ```json
/// {
///   "results": {
///     "bindings": [
///       { "var1": { "value": "..." }, "var2": { "value": "..." } },
///       ...
///     ]
///   }
/// }
/// ```
fn parse_sparql_json(json_str: &str) -> Result<Vec<SparqlRow>, SparqlError> {
    let parsed: Value = serde_json::from_str(json_str)?;

    let bindings = parsed
        .get("results")
        .and_then(|r| r.get("bindings"))
        .and_then(|b| b.as_array())
        .ok_or_else(|| SparqlError::ParseError("Missing results.bindings".into()))?;

    let mut rows = Vec::new();
    for binding in bindings {
        let obj = binding
            .as_object()
            .ok_or_else(|| SparqlError::ParseError("Binding is not an object".into()))?;

        let mut row = SparqlRow::new();
        for (var_name, var_val) in obj {
            if let Some(value) = var_val.get("value").and_then(|v| v.as_str()) {
                row.insert(var_name.clone(), value.to_string());
            }
        }
        rows.push(row);
    }

    Ok(rows)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_sparql_json() {
        let json = r#"{
            "results": {
                "bindings": [
                    {
                        "s": { "type": "uri", "value": "http://example.org/1" },
                        "p": { "type": "uri", "value": "http://example.org/name" }
                    },
                    {
                        "s": { "type": "uri", "value": "http://example.org/2" },
                        "p": { "type": "literal", "value": "hello" }
                    }
                ]
            }
        }"#;

        let rows = parse_sparql_json(json).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["s"], "http://example.org/1");
        assert_eq!(rows[1]["p"], "hello");
    }

    #[test]
    fn test_parse_empty_results() {
        let json = r#"{ "results": { "bindings": [] } }"#;
        let rows = parse_sparql_json(json).unwrap();
        assert!(rows.is_empty());
    }

    #[test]
    fn test_parse_invalid_json() {
        let result = parse_sparql_json("not json");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_missing_bindings() {
        let json = r#"{ "results": {} }"#;
        let result = parse_sparql_json(json);
        assert!(result.is_err());
    }

    #[test]
    fn test_error_display() {
        let err = SparqlError::ParseError("test error".into());
        assert!(format!("{err}").contains("test error"));
    }

    /// Integration test — only runs when not in `--short` mode.
    /// Queries a real SPARQL endpoint.
    #[test]
    #[ignore] // Run with: cargo test -p sparqlclient -- --ignored
    fn test_dbpedia_live_query() {
        let results = dbpedia_query("SELECT ?s ?p WHERE { ?s ?p \"Berlin\"@en } LIMIT 3")
            .expect("DBpedia query failed");
        assert!(!results.is_empty(), "Should get at least one result from DBpedia");
        println!("DBpedia results: {results:#?}");
    }

    #[test]
    #[ignore]
    fn test_wikidata_live_query() {
        let results = wikidata_query("SELECT ?s ?p WHERE { ?s ?p \"Bill Gates\"@en } LIMIT 3")
            .expect("Wikidata query failed");
        assert!(!results.is_empty(), "Should get at least one result from Wikidata");
    }
}
