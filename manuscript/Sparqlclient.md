# Network Clients: Querying Knowledge Graphs via SPARQL

In 1999, Tim Berners-Lee — who had already invented the World Wide Web — articulated a grander vision: the **Semantic Web**. Where the existing web linked documents for humans to read, the Semantic Web would link data in a form that machines could reason about. Resources — people, places, concepts, relationships — would be described in a universal language called RDF (Resource Description Framework), and machines could traverse these links to discover, integrate, and reason about information from any source.

The realization of that vision is the **Linked Open Data** cloud: billions of facts encoded as RDF triples, published by governments, universities, museums, scientific databases, and encyclopedic projects. The two most important sources are:

- **DBpedia**: The structured backbone of Wikipedia, extracting millions of facts about people, places, companies, and events from Wikipedia's infoboxes.
- **Wikidata**: A collaboratively maintained knowledge graph with hundreds of millions of factual statements, curated by human editors and bots, and continuously updated.

**SPARQL** (SPARQL Protocol and RDF Query Language) is the SQL of the Semantic Web — a standard query language for retrieving data from RDF stores. A SPARQL endpoint is a web service that accepts SPARQL queries and returns structured results. DBpedia and Wikidata both expose public SPARQL endpoints, making their entire knowledge graphs accessible to any program that can send an HTTP request.

Why does this matter for AI? Large Language Models are powerful, but they have two well-known limitations: they hallucinate (generate plausible-sounding false statements), and their knowledge is frozen at training time. Knowledge graphs are the opposite: their facts are explicitly authored, citable, updateable, and machine-verifiable. Combining LLMs with knowledge graphs — using SPARQL queries to ground LLM outputs in verifiable facts, or to retrieve current information not in training data — is one of the most active areas in applied AI. The Knowledge Base Navigator chapter, two chapters after this one, demonstrates this combination using Gemini to identify entities and to fill in the facts.

In this chapter we build a client library for querying SPARQL endpoints. This project is ported from the Common Lisp `sparql` library.

The source code for this chapter is in the **sparqlclient** crate.


## Crate Dependencies

The **sparqlclient** crate depends on the blocking HTTP engine `reqwest`, `serde` and `serde_json` for dynamic JSON parsing, and `urlencoding` to properly encode SPARQL query strings for URL transmission:

```toml
[package]
name = "sparqlclient"
version = "0.1.0"
edition = "2021"

[dependencies]
reqwest = { version = "0.12", features = ["blocking", "json"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
urlencoding = "2"
```

We use `reqwest`'s `blocking` feature rather than its async API to keep the code simple and synchronous. For applications that need to fire many SPARQL queries concurrently — a batch enrichment pipeline, for example — the async API with `tokio` would be the right choice, but adds complexity that this introductory library does not need.


## Custom Error Enums

Network and parse operations fail in distinct ways: the connection might drop, the server might return invalid JSON, or the JSON might not conform to the SPARQL results format. Wrapping all failures into a single `Box<dyn Error>` loses the distinction between transport failures, JSON syntax errors, and result-shape errors. A typed enum preserves that distinction:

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
            SparqlError::Http(e) => {
                write!(f, "HTTP error: ")?;
                write_with_causes(f, e)
            }
            SparqlError::Json(e) => write!(f, "JSON parse error: {e}"),
            SparqlError::ParseError(msg) => write!(f, "SPARQL parse error: {msg}"),
        }
    }
}

/// Write `err` followed by each of its underlying causes, separated by
/// `": "`.
///
/// `reqwest` errors are layered: the top-level message ("error sending
/// request") rarely says *why*. The real cause ("connection refused", a TLS
/// failure, ...) is found by following `source()` down the chain.
fn write_with_causes(f: &mut fmt::Formatter<'_>, err: &dyn std::error::Error) -> fmt::Result {
    write!(f, "{err}")?;
    let mut cause = err.source();
    while let Some(c) = cause {
        write!(f, ": {c}")?;
        cause = c.source();
    }
    Ok(())
}

impl std::error::Error for SparqlError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SparqlError::Http(e) => Some(e),
            SparqlError::Json(e) => Some(e),
            SparqlError::ParseError(_) => None,
        }
    }
}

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
```

Implementing `From<reqwest::Error>` and `From<serde_json::Error>` for `SparqlError` is the critical piece. It enables the `?` operator to automatically convert errors from both libraries into our `SparqlError` type. Inside any function returning `Result<T, SparqlError>`, you can write `reqwest_call?` and `serde_json_call?` and the compiler inserts the conversion. This is Rust's answer to exception inheritance hierarchies: explicit, type-safe, and visible in the function signature.

A caller who receives a `SparqlError` can match on its variants to choose a handling policy. Every non-success HTTP status becomes `Http`, including both a malformed query (400) and a rate limit (429), so inspect the underlying `reqwest::Error::status()` before deciding whether to retry. `Json` identifies malformed JSON, while `ParseError` means the JSON was valid but did not have the expected SPARQL result shape. With a bare `Box<dyn Error>`, these distinctions are lost.


## Sending and Parsing SPARQL Queries

We represent a row of SPARQL results as a `HashMap` mapping variable names to their string values. This deliberately simple type handles the heterogeneous result sets that SPARQL produces — different queries bind different variables — without requiring query-specific struct definitions:

```rust
use std::collections::HashMap;

pub type SparqlRow = HashMap<String, String>;
```

The DBpedia and Wikidata endpoints each have their own URL formats, but both return SPARQL 1.1 JSON results:

```rust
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
    execute_sparql_get(&build_query_url("https://dbpedia.org/sparql", query))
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
    execute_sparql_get(&build_query_url(
        "https://query.wikidata.org/bigdata/namespace/wdq/sparql",
        query,
    ))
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
    execute_sparql_get(&build_query_url(endpoint, query))
}

/// Build a GET URL for a SPARQL endpoint, appending the encoded query.
///
/// Uses `&` instead of `?` when the endpoint already carries a query string.
fn build_query_url(endpoint: &str, query: &str) -> String {
    let encoded = urlencoding::encode(query);
    let sep = if endpoint.contains('?') { '&' } else { '?' };
    format!("{endpoint}{sep}query={encoded}&format=json")
}

/// Shared HTTP client: building one `Client` per request would throw away
/// connection pooling on every call.
fn http_client() -> &'static reqwest::blocking::Client {
    static CLIENT: std::sync::OnceLock<reqwest::blocking::Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::blocking::Client::builder()
            .user_agent("RustSparqlClient/0.1")
            .build()
            .expect("failed to build HTTP client")
    })
}

/// Execute a SPARQL GET request and parse the JSON response.
///
/// # Rust Concept: `reqwest` blocking client
///
/// `reqwest::blocking` provides a synchronous HTTP client.
/// For async code, you'd use `reqwest::Client` with `tokio`.
fn execute_sparql_get(url: &str) -> Result<Vec<SparqlRow>, SparqlError> {
    let body = http_client().get(url).send()?.error_for_status()?.text()?;
    parse_sparql_json(&body)
}
```

The `urlencoding::encode` call is essential: SPARQL queries contain spaces, newlines, braces, and other characters that would corrupt a URL if embedded literally. URL encoding converts these to percent-encoded sequences (`%20`, `%0A`, `%7B`) that HTTP infrastructure transmits safely. Without this encoding, complex SPARQL queries would silently produce malformed requests and mysterious errors.

`build_query_url` is shared by all three public functions. It picks `&` instead of `?` as the separator when the endpoint URL already has a query string (for example `.../sparql?default-graph-uri=X`), so we never produce a URL with two `?` characters.

`http_client` uses the same `OnceLock` pattern we saw for lexicons in earlier chapters, this time for a `reqwest::blocking::Client`. A `Client` keeps a pool of open connections, so building it once and reusing it makes repeated queries faster than creating a new client per request. In `execute_sparql_get`, `error_for_status()?` turns an HTTP error status such as 400 (a malformed query) or 429 (rate limited) into an `Err`, instead of trying to parse an HTML error page as JSON.

The `Display` implementation for `SparqlError::Http` prints the whole chain of underlying causes via `write_with_causes`. `reqwest`'s top-level message, "error sending request for url (...)", hides the actual reason (DNS failure, connection refused, TLS problem), which is only found by walking `source()`. Printing the full chain makes network problems far easier to diagnose.

The `User-Agent` header requirement is real-world behavior of public endpoints: Wikidata in particular rate-limits and blocks requests that do not identify their client. Providing a descriptive user agent string is good HTTP citizenship and prevents your queries from being blocked.

### Parsing the SPARQL JSON Format

The SPARQL 1.1 Query Results JSON Format is a standardized structure:

```json
{
  "results": {
    "bindings": [
      {
        "s": { "type": "uri", "value": "http://dbpedia.org/resource/Berlin" },
        "p": { "type": "uri", "value": "http://www.w3.org/2000/01/rdf-schema#label" }
      }
    ]
  }
}
```

Each binding maps variable names to objects containing a `type` and a `value`. We use `serde_json::Value` — a dynamically typed JSON representation — to navigate this structure without defining a matching struct hierarchy:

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

The navigation chain `parsed.get("results").and_then(|r| r.get("bindings")).and_then(|b| b.as_array())` demonstrates `Option` chaining. Each `.and_then` continues only if the previous step returned `Some`, threading the navigation through nested JSON levels. If any level is missing or has the wrong type, the chain short-circuits to `None`, which `ok_or_else` converts to a `SparqlError::ParseError`. The error message identifies exactly which level of the expected structure was missing.

We extract only the `"value"` field from each binding object, discarding `"type"` and `"datatype"` metadata. For most AI applications — entity resolution, fact retrieval, knowledge graph navigation — the string value is what matters. Applications that need to distinguish URIs from literals can extend this by also extracting `"type"`.


## Running the Example

```rust
use sparqlclient::{dbpedia_query, wikidata_query, SparqlError, SparqlRow};

/// Print query results, or the error if the query failed.
///
/// Each row is a `HashMap`, whose iteration order is random, so we sort the
/// variable names to get the same output every run.
fn print_results(results: Result<Vec<SparqlRow>, SparqlError>) {
    match results {
        Ok(rows) => {
            println!("Found {} results:", rows.len());
            for (i, row) in rows.iter().enumerate() {
                println!("  [{i}]");
                let mut vars: Vec<&String> = row.keys().collect();
                vars.sort();
                for var in vars {
                    println!("    {var}: {}", row[var]);
                }
            }
        }
        Err(e) => println!("Query error: {e}"),
    }
}

fn main() {
    // === DBpedia Query ===
    println!("=== DBpedia Query ===\n");

    let query = "SELECT ?s ?p WHERE { ?s ?p \"Berlin\"@en } LIMIT 5";
    println!("Query: {query}\n");
    print_results(dbpedia_query(query));

    // === Wikidata Query ===
    println!("\n=== Wikidata Query ===\n");

    // Humans (Q5) with citizenship Germany (Q183) and occupation
    // computer scientist (Q82594).
    let query = r#"SELECT ?item ?itemLabel WHERE {
  ?item wdt:P31 wd:Q5;
        wdt:P27 wd:Q183;
        wdt:P106 wd:Q82594.
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
} LIMIT 5"#;
    println!("Query: (German computer scientists, limit 5)\n");
    print_results(wikidata_query(query));

    println!("\nAll examples completed successfully!");
}
```

The Wikidata query finds German computer scientists using Wikidata's property codes: `wdt:P31 wd:Q5` means "instance of human", `wdt:P27 wd:Q183` means "country of citizenship: Germany", `wdt:P106 wd:Q82594` means "occupation: computer scientist". The `SERVICE wikibase:label` clause asks Wikidata to resolve entity IDs to human-readable labels.

Run it with an active internet connection:

```bash
$ cargo run --example sparqlclient-example -p sparqlclient
=== DBpedia Query ===

Query: SELECT ?s ?p WHERE { ?s ?p "Berlin"@en } LIMIT 5

Found 5 results:
  [0]
    p: http://www.w3.org/2004/02/skos/core#prefLabel
    s: http://dbpedia.org/resource/Category:Berlin
  [1]
    p: http://xmlns.com/foaf/0.1/nick
    s: http://dbpedia.org/resource/9th_Guards_Artillery_Brigade
  [2]
    p: http://xmlns.com/foaf/0.1/name
    s: http://dbpedia.org/resource/SS_Arabic_(1920)
  [3]
    p: http://xmlns.com/foaf/0.1/name
    s: http://dbpedia.org/resource/Long-a-Coming_Depot
  [4]
    p: http://xmlns.com/foaf/0.1/name
    s: http://dbpedia.org/resource/Berlin_(Seedorf)

=== Wikidata Query ===

Query: (German computer scientists, limit 5)

Found 5 results:
  [0]
    item: http://www.wikidata.org/entity/Q1697321
    itemLabel: Johannes Buchmann
  [1]
    item: http://www.wikidata.org/entity/Q1707746
    itemLabel: Phillip Müller
  [2]
    item: http://www.wikidata.org/entity/Q1709073
    itemLabel: Peter Göhner
  [3]
    item: http://www.wikidata.org/entity/Q1715475
    itemLabel: Jörg R. J. Schirra
  [4]
    item: http://www.wikidata.org/entity/Q1715523
    itemLabel: Jörg Siekmann

All examples completed successfully!
```

*(Note: these are live public endpoints, so your results will differ as the data changes. The variable names in each row are sorted because `SparqlRow` is a `HashMap`, whose iteration order is random; the example sorts the keys so the output is stable from run to run. The Wikidata query selects humans (`wd:Q5`) with German citizenship (`wdt:P27 wd:Q183`) and the occupation computer scientist (`wdt:P106 wd:Q82594`), and the `wikibase:label` service supplies the readable `?itemLabel`.)*


## Wrap-up

The SPARQL client is a compact but powerful interface to humanity's largest public knowledge bases. With about 250 lines of Rust (including documentation comments), you can interrogate DBpedia and Wikidata with the same query language used by professional semantic web engineers, bioinformaticians, and digital humanities scholars.

The patterns here — typed error enums with `From` conversions, `Option` chaining for safe JSON navigation, `urlencoding` for safe URL construction — are the same patterns that appear in production data-pipeline code at scale. The approach of using `serde_json::Value` for dynamic JSON structures (rather than rigid typed structs) is particularly useful for APIs where the response schema varies by query, which is the normal case for SPARQL endpoints.

The knowledge graph connection matters beyond this chapter: Wikidata alone contains over 11 billion statements about 100 million entities, continuously maintained and updated. Integrating this into your AI applications gives them access to verified, citable facts that no language model's training data can fully replicate. The Knowledge Base Navigator chapter builds on this idea two chapters from now, after the Ollama chapter — combining an LLM's ability to identify and describe entities with retrieved knowledge to create an interactive navigator.
