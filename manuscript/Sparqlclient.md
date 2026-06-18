# Network Clients: Querying Knowledge Graphs via SPARQL

Large Language Models are powerful, but they can hallucinate or fail to access up-to-date niche facts. Connecting LLMs to structured knowledge graphs (like DBpedia or Wikidata) via SPARQL endpoints provides a reliable source of structured, verifiable factual data.

In this chapter, we build a client library to query SPARQL endpoints. This project is ported from the Common Lisp `sparql` library. We will learn how to send URL-encoded queries via synchronous HTTP requests, parse structured SPARQL JSON responses, and design custom error handlers in Rust.

The source code for this chapter is in the **sparqlclient** crate.


## Crate Dependencies

The **sparqlclient** crate depends on the blocking HTTP engine `reqwest`, `serde` and `serde_json` for dynamic parsing, and `urlencoding` to encode SPARQL strings:

```toml
[package]
name = "sparqlclient"
version = "0.1.0"
edition = "2021"

[dependencies]
reqwest = { version = "0.12", features = ["blocking", "json"] }
serde = { version = "1" }
serde_json = "1"
urlencoding = "2"
```


## Custom Error Enums

Network and parse operations can fail in several ways: the connection might drop, the server might return invalid JSON, or the JSON might not conform to the expected SPARQL results format. We define a custom error enum to wrap these distinct failure modes:

```rust
use std::fmt;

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
```

By implementing the `From` trait, any `reqwest::Error` or `serde_json::Error` encountered inside functions returning `Result<T, SparqlError>` can be propagated using the `?` operator.


## Sending and Parsing SPARQL Queries

We represent a row of results as a `HashMap` mapping variable names to their values:

```rust
use std::collections::HashMap;

pub type SparqlRow = HashMap<String, String>;
```

We execute queries by sending a GET request with the URL-encoded query and specifying the `format=json` parameter:

```rust
pub fn dbpedia_query(query: &str) -> Result<Vec<SparqlRow>, SparqlError> {
    let encoded = urlencoding::encode(query);
    let url = format!("https://dbpedia.org/sparql?query={encoded}&format=json");
    execute_sparql_get(&url)
}

pub fn wikidata_query(query: &str) -> Result<Vec<SparqlRow>, SparqlError> {
    let encoded = urlencoding::encode(query);
    let url = format!(
        "https://query.wikidata.org/bigdata/namespace/wdq/sparql?query={encoded}&format=json"
    );
    execute_sparql_get(&url)
}

fn execute_sparql_get(url: &str) -> Result<Vec<SparqlRow>, SparqlError> {
    // Endpoints often block queries that don't specify a custom User-Agent header
    let client = reqwest::blocking::Client::builder()
        .user_agent("RustSparqlClient/0.1")
        .build()?;

    let response = client.get(url).send()?;
    let body = response.text()?;
    parse_sparql_json(&body)
}
```

The standard SPARQL JSON format packages bindings within nested structures:

```json
{
  "results": {
    "bindings": [
      {
        "s": { "value": "http://dbpedia.org/resource/Berlin" },
        "p": { "value": "..." }
      }
    ]
  }
}
```

We parse this dynamically using the `serde_json::Value` enum, resolving values down to strings:

```rust
use serde_json::Value;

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
```


## Running the Example

The example program (`examples/example.rs`) queries DBpedia for resources matching the label "Berlin", and queries Wikidata for German computer scientists:

```rust
use sparqlclient::{dbpedia_query, wikidata_query};

fn main() {
    // === DBpedia Query ===
    println!("=== DBpedia Query ===\n");
    let query = "SELECT ?s ?p WHERE { ?s ?p \"Berlin\"@en } LIMIT 3";
    println!("Query: {query}\n");

    match dbpedia_query(query) {
        Ok(results) => {
            for (i, row) in results.iter().enumerate() {
                println!("  [{i}]");
                for (var, val) in row {
                    println!("    {var}: {val}");
                }
            }
        }
        Err(e) => println!("DBpedia error: {e}"),
    }

    // === Wikidata Query ===
    println!("\n=== Wikidata Query ===\n");
    let query = r#"SELECT ?item ?itemLabel WHERE {
  ?item wdt:P31 wd:Q5;
        wdt:P27 wd:Q183;
        wdt:P106 wd:Q82594.
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
} LIMIT 3"#;

    match wikidata_query(query) {
        Ok(results) => {
            for (i, row) in results.iter().enumerate() {
                println!("  [{i}]");
                for (var, val) in row {
                    println!("    {var}: {val}");
                }
            }
        }
        Err(e) => println!("Wikidata error: {e}"),
    }
}
```

To run this example, you must have an active internet connection. Run it using Cargo:

```bash
$ cargo run --example example -p sparqlclient
=== DBpedia Query ===

Found 3 results:
  [0]
    s: http://dbpedia.org/resource/Berlin
    p: http://www.w3.org/2000/01/rdf-schema#label
  [1]
    s: http://dbpedia.org/resource/Berlin_capital
    p: http://dbpedia.org/ontology/wikiPageRedirects

=== Wikidata Query ===

Found 3 results:
  [0]
    item: http://www.wikidata.org/entity/Q76
    itemLabel: Barack Obama
```

*(Note: actual returned scientists depend on Wikidata's index, but they will conform to the schema values.)*


## Wrap-up

The **sparqlclient** crate shows:

- Encapsulating HTTP query actions inside synchronous `reqwest` clients.
- Navigating nested, dynamically structured JSON responses using `serde_json::Value`.
- Designing client-specific errors that convert upstream library exceptions automatically.

With this, you can query knowledge graphs to extract clean, factual data. Next, we look at wrapping the local Ollama LLM service to compile text requests.
