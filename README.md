# Rust Learning Projects

A collection of Rust projects ported from my Common Lisp and Java AI/NLP codebases.
Each project is a crate within a Cargo workspace, with its own unit tests and documentation.

## Projects

### Foundation (String & Text Processing)

| # | Crate | Source | Rust Concepts |
|---|-------|--------|---------------|
| 1 | [stringutils](stringutils/) | CL `myutils` | `&str` vs `String`, `Result<T,E>`, `#[cfg(test)]` |
| 2 | [texttoken](texttoken/) | CL `myutils` + Java tokenizer | Iterators, `char` methods, builder pattern |

### NLP Pipeline

| # | Crate | Source | Rust Concepts |
|---|-------|--------|---------------|
| 3 | [fasttag](fasttag/) | CL `fasttag` | `include_str!`, `OnceLock`, `HashMap` |
| 4 | [entities](entities/) | CL `entities` | Structs + `#[derive]`, enums, embedded data |
| 5 | [categorize](categorize/) | CL `categorize_summarize` | `sort_by`, scoring, `Vec::retain` |

### Classic AI Algorithms

| # | Crate | Source | Rust Concepts |
|---|-------|--------|---------------|
| 6 | [mazesearch](mazesearch/) | Java `search/graph` | Traits, `VecDeque`, BFS/DFS |
| 7 | [genetic](genetic/) | Java `genetic-algorithms` | Closures (`Fn`), `rand` crate, `Vec<bool>` |
| 8 | [neural](neural/) | Java `neuralnetworks` | 2D `Vec`, `serde` serialization, `f64` math |

### Network/API Clients

| # | Crate | Source | Rust Concepts |
|---|-------|--------|---------------|
| 9 | [sparqlclient](sparqlclient/) | CL `sparql` | `reqwest`, `serde_json`, custom error types |
| 10 | [ollamaclient](ollamaclient/) | CL `ollama` | HTTP POST, `std::env`, `Default` trait |

### Deep Learning

| # | Crate | Source | Rust Concepts |
|---|-------|--------|---------------|
| 11 | [microgpt](Karpathy_MicroGPT/) | CL `Karpathy_MicroGPT` | `Rc<RefCell<T>>`, scalar autograd, reverse-mode AD, `HashMap` state dict |

### More Projects

| Crate | What It Does | Rust Concepts |
|-------|--------------|---------------|
| [graphsearch](graphsearch/) | Generic weighted graph search: BFS, DFS, A\* | Generics with trait bounds, `BinaryHeap`, closures |
| [Probability](Probability/) | Bayesian inference, correlation, frequentist tests | Custom error enums, closures, result structs |
| [symbolic-math](symbolic-math/) | Polynomial algebra, differentiation, integration | Operator overloading, enums with data |
| [openaiclient](openaiclient/) | OpenAI chat completions and tool use | `serde` attributes, `Option` fields, `Box<dyn Error>` |
| [knowledge-base-navigator](knowledge-base-navigator/) | Two-stage Gemini entity explorer (REPL) | let-else, stdin handling, HTTP headers |
| [lightpanda](lightpanda/) | Client for the Lightpanda headless browser | `std::process::Command`, `FromStr` |
| [webkit-rust](webkit-rust/) | Native macOS apps with WKWebView (macOS only) | C FFI, `unsafe`, `catch_unwind`, `Drop` |

## Quick Start

```bash
# Build everything
cargo build

# Run all tests
cargo test

# Run tests for a single crate
cargo test -p stringutils

# Run integration tests (require network/services)
cargo test -- --ignored

# Generate documentation
cargo doc --open
```

## Rust Concepts Index

| Concept | Crates |
|---------|--------|
| Ownership & borrowing (`&str` vs `String`) | stringutils, texttoken, fasttag |
| `Result<T, E>` error handling | stringutils, sparqlclient, ollamaclient |
| `HashMap` | fasttag, entities, categorize |
| `include_str!` compile-time embedding | fasttag, entities |
| Traits & trait objects | mazesearch, genetic |
| Closures & `Fn` traits | genetic, categorize |
| `serde` / `serde_json` | neural, sparqlclient, ollamaclient |
| `reqwest` HTTP client | sparqlclient, ollamaclient |
| `rand` crate | genetic, neural |
| `VecDeque` | mazesearch |
| Iterators & combinators | texttoken, categorize, entities |
| `OnceLock` lazy initialization | fasttag, entities |
| Builder pattern | texttoken, ollamaclient |
| `#[derive]` macros | entities, neural, ollamaclient |
| Custom error types | sparqlclient, ollamaclient |
| `cargo test` & `#[cfg(test)]` | All |
| Doc comments & `cargo doc` | All |

## Source Codebases

- **Common Lisp**: [loving-common-lisp](https://github.com/mark-watson/loving-common-lisp)
- **Java**: [Java-AI-Book](https://github.com/mark-watson/Java-AI-Book)

## License

Copyright Mark Watson. Apache 2 License.
