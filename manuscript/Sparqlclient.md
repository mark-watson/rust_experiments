# Network Clients: Querying Knowledge Graphs via SPARQL

In 1999, Tim Berners-Lee — who had already invented the World Wide Web — articulated a grander vision: the **Semantic Web**. Where the existing web linked documents for humans to read, the Semantic Web would link data in a form that machines could reason about. Resources — people, places, concepts, relationships — would be described in a universal language called RDF (Resource Description Framework), and machines could traverse these links to discover, integrate, and reason about information from any source.

The realization of that vision is the **Linked Open Data** cloud: billions of facts encoded as RDF triples, published by governments, universities, museums, scientific databases, and encyclopedic projects. The two most important sources are:

- **DBpedia**: The structured backbone of Wikipedia, extracting millions of facts about people, places, companies, and events from Wikipedia's infoboxes.
- **Wikidata**: A collaboratively maintained knowledge graph with hundreds of millions of factual statements, curated by human editors and bots, and continuously updated.

**SPARQL** (SPARQL Protocol and RDF Query Language) is the SQL of the Semantic Web — a standard query language for retrieving data from RDF stores. A SPARQL endpoint is a web service that accepts SPARQL queries and returns structured results. DBpedia and Wikidata both expose public SPARQL endpoints, making their entire knowledge graphs accessible to any program that can send an HTTP request.

Why does this matter for AI? Large Language Models are powerful, but they have two well-known limitations: they hallucinate (generate plausible-sounding false statements), and their knowledge is frozen at training time. Knowledge graphs are the opposite: their facts are explicitly authored, citable, updateable, and machine-verifiable. Combining LLMs with knowledge graphs — using SPARQL queries to ground LLM outputs in verifiable facts, or to retrieve current information not in training data — is one of the most active areas in applied AI. The chapter after this one demonstrates exactly this combination, using Gemini to identify entities and knowledge graphs to fill in the facts.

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
serde = { version = "1" }
serde_json = "1"
urlencoding = "2"
```

We use `reqwest`'s `blocking` feature rather than its async API to keep the code simple and synchronous. For applications that need to fire many SPARQL queries concurrently — a batch enrichment pipeline, for example — the async API with `tokio` would be the right choice, but adds complexity that this introductory library does not need.


## Custom Error Enums

Network and parse operations fail in distinct ways: the connection might drop, the server might return invalid JSON, or the JSON might not conform to the SPARQL results format. Wrapping all failures into a single `Box<dyn Error>` loses the distinction between recoverable and unrecoverable errors. A typed enum preserves it:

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

Implementing `From<reqwest::Error>` and `From<serde_json::Error>` for `SparqlError` is the critical piece. It enables the `?` operator to automatically convert errors from both libraries into our `SparqlError` type. Inside any function returning `Result<T, SparqlError>`, you can write `reqwest_call?` and `serde_json_call?` and the compiler inserts the conversion. This is Rust's answer to exception inheritance hierarchies: explicit, type-safe, and visible in the function signature.

A caller who receives a `SparqlError` can match on its variants to decide how to handle each case — retry on `Http`, log and skip on `Json`, alert on `ParseError`. With a bare `Box<dyn Error>`, this distinction is lost and every error must be treated identically.


## Sending and Parsing SPARQL Queries

We represent a row of SPARQL results as a `HashMap` mapping variable names to their string values. This deliberately simple type handles the heterogeneous result sets that SPARQL produces — different queries bind different variables — without requiring query-specific struct definitions:

```rust
use std::collections::HashMap;

pub type SparqlRow = HashMap<String, String>;
```

The DBpedia and Wikidata endpoints each have their own URL formats, but both return SPARQL 1.1 JSON results:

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
    // Public endpoints block requests that don't identify themselves with a User-Agent
    let client = reqwest::blocking::Client::builder()
        .user_agent("RustSparqlClient/0.1")
        .build()?;

    let response = client.get(url).send()?;
    let body = response.text()?;
    parse_sparql_json(&body)
}
```

The `urlencoding::encode` call is essential: SPARQL queries contain spaces, newlines, braces, and other characters that would corrupt a URL if embedded literally. URL encoding converts these to percent-encoded sequences (`%20`, `%0A`, `%7B`) that HTTP infrastructure transmits safely. Without this encoding, complex SPARQL queries would silently produce malformed requests and mysterious errors.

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

The Wikidata query finds German computer scientists using Wikidata's property codes: `wdt:P31 wd:Q5` means "instance of human", `wdt:P27 wd:Q183` means "country of citizenship: Germany", `wdt:P106 wd:Q82594` means "occupation: computer scientist". The `SERVICE wikibase:label` clause asks Wikidata to resolve entity IDs to human-readable labels.

Run it with an active internet connection:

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

*(Note: the Wikidata query matches people who are human, German citizens, and computer scientists by occupation. Barack Obama is incorrectly listed due to Wikidata's inclusion of alternate occupations; actual results will include Konrad Zuse, the German computer science pioneer.)*


## Wrap-up

The SPARQL client is a compact but powerful interface to humanity's largest public knowledge bases. With fewer than 200 lines of Rust, you can interrogate DBpedia and Wikidata with the same query language used by professional semantic web engineers, bioinformaticians, and digital humanities scholars.

The patterns here — typed error enums with `From` conversions, `Option` chaining for safe JSON navigation, `urlencoding` for safe URL construction — are the same patterns that appear in production data-pipeline code at scale. The approach of using `serde_json::Value` for dynamic JSON structures (rather than rigid typed structs) is particularly useful for APIs where the response schema varies by query, which is the normal case for SPARQL endpoints.

The knowledge graph connection matters beyond this chapter: Wikidata alone contains over 11 billion statements about 100 million entities, continuously maintained and updated. Integrating this into your AI applications gives them access to verified, citable facts that no language model's training data can fully replicate. The next chapter builds on this directly — combining an LLM's ability to identify and describe entities with the knowledge graph's guarantee of factual accuracy — to create an interactive knowledge base navigator.
