# sparqlclient

A SPARQL endpoint client for querying DBpedia and Wikidata, ported from Common Lisp `sparql`.

## Rust Concepts Covered

| Concept | Where |
|---------|-------|
| `reqwest` (blocking) | HTTP GET requests to SPARQL endpoints |
| `serde_json::Value` | Parsing dynamic JSON without full struct typing |
| Custom error types | `SparqlError` enum with Http, Json, Parse variants |
| `From` trait | Automatic error conversion for `?` operator |
| `Result<T, E>` | All public functions return `Result` |
| `urlencoding` | URL-encoding SPARQL queries |
| `#[ignore]` tests | Integration tests that hit live endpoints |

## API

| Function | Description |
|----------|-------------|
| `dbpedia_query(sparql)` | Query DBpedia → `Vec<SparqlRow>` |
| `wikidata_query(sparql)` | Query Wikidata → `Vec<SparqlRow>` |
| `custom_query(endpoint, sparql)` | Query any SPARQL endpoint |

A `SparqlRow` is a `HashMap<String, String>` mapping variable names to values.

## Build & Test

```bash
# Unit tests (offline)
cargo test -p sparqlclient

# Integration tests (requires internet)
cargo test -p sparqlclient -- --ignored
```

## Example

```rust,no_run
use sparqlclient::dbpedia_query;

let results = dbpedia_query(
    "SELECT ?s ?p WHERE { ?s ?p \"Berlin\"@en } LIMIT 5"
).expect("Query failed");

for row in &results {
    for (var, val) in row {
        println!("{var}: {val}");
    }
}
```

Run the full example (requires internet access):

```bash
cargo run --example sparqlclient-example
```

## Source

Ported from [loving-common-lisp/src/sparql](https://github.com/mark-watson/loving-common-lisp).

## License

Copyright Mark Watson. Apache 2 License.
