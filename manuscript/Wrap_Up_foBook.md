# Book Wrap-up

We have covered a lot of ground — from stripping punctuation off raw strings to running local language models, from symbolic polynomial algebra to native desktop applications. The journey was intentional: rather than surveying AI from the outside, we built every component from scratch, learning Rust by building things that are genuinely useful.

## What We Built

The packages covered in this book are listed below. The 15 library crates can be imported into your own projects today; **knowledge-base-navigator** and **five-ai-friends** are standalone binaries.

| Crate | What It Does |
|-------|-------------|
| **stringutils** | String helper functions: `&str` vs `String`, `Result<T, E>`, URI sanitization |
| **texttoken** | Configurable text tokenizer using the builder pattern and UTF-8-safe character iteration |
| **fasttag** | Brill-style part-of-speech tagger using `include_str!` and `OnceLock` |
| **entities** | Dictionary-based named entity recognition with sliding window matching |
| **categorize** | Keyword-weighted text categorization and Luhn-style extractive summarization |
| **mazesearch** | BFS and DFS graph search using the `GraphSearch` trait and `VecDeque` |
| **graphsearch** | Generic weighted graph search: BFS, DFS, and A\* (a zero heuristic makes A\* behave like Dijkstra) |
| **genetic** | Genetic algorithm framework with rank selection, elitism, and `Fn` closure fitness functions |
| **neural** | Backpropagation neural network with `serde` serialization for trained weight persistence |
| **Probability** | Bayesian inference with updatable priors, correlation coefficients, and frequentist z-tests |
| **symbolic-math** | Polynomial algebra with operator overloading, symbolic differentiation, and integration |
| **sparqlclient** | SPARQL endpoint client for DBpedia and Wikidata knowledge graph queries |
| **ollamaclient** | Ollama LLM client with `reqwest`, custom error types, and environment variable configuration |
| **knowledge-base-navigator** | Two-stage Gemini API pipeline for entity extraction and encyclopedic retrieval |
| **webkit-rust** | Native macOS desktop app framework using WebKit, Cocoa FFI, and a JSON bridge |
| **python_rust_interop** | Calling Rust from Python through the C ABI and `ctypes`, with three estimators for pi |
| **five-ai-friends** | Five asynchronous LLM agents with role prompts, private inboxes, broadcast and direct-message routing, and concise logs |

These crates form a reusable toolkit whose real power emerges when you combine them. The workspace also contains three additional crates not covered in this edition: `openaiclient`, `lightpanda`, and `microgpt`. Here are three ideas for what you could build this afternoon:

**An intelligent document digest**: pipe a folder of news articles through `texttoken` and `entities` to extract all people, companies, and countries mentioned. Use `categorize` to assign each article a topic. Then ask `ollamaclient` to write a two-sentence synthesis of the day's most important developments in each category, naming the specific entities involved. The result is a private, local, customizable news briefing that respects your reading priorities and costs nothing per query.

**A knowledge-enriched fact checker**: take any claim — "Company X was founded in Year Y by Person Z" — and run it through `sparqlclient` to retrieve the corresponding DBpedia entries, then compare the claimed facts against the structured data. Flag mismatches with a confidence score. This is a simple but genuinely useful tool for journalism, market research, or academic fact-checking.

**An interactive NLP workbench**: build a `webkit-rust` desktop application that accepts a paragraph of text, runs it through the full NLP pipeline (tokenize → POS tag → entities → categorize → summarize), and displays each stage's output in a tabbed interface. Register bridge handlers for each pipeline stage so clicking a word shows its POS tag, clicking a highlighted entity shows its Wikipedia summary, and a "Summarize" button calls `ollamaclient` for an LLM-generated abstract. This is a complete, interactive AI tool that runs entirely on your local machine.

## Rust Concepts We Practiced

Across these projects we practiced the full range of idiomatic Rust:

- **Ownership and borrowing** — `&str` vs `String`, reference lifetimes, move semantics
- **Error handling** — `Result<T, E>`, the `?` operator, custom error enums with `From` conversions
- **Traits** — `GraphSearch`, `Display`, `Error`, `Drop`, `Default`, `PartialEq`, `Ord`
- **Trait objects** — `Box<dyn GraphSearch>`, `Box<dyn Fn(Value) -> Value + 'static>`
- **Generics** — `Graph<T: Eq + Hash + Clone>`, `GeneticAlgorithm<F: Fn(&[bool]) -> f64>`
- **Closures** — fitness functions, likelihood functions, bridge handlers, iterator adaptors
- **Iterators** — `filter_map`, `map`, `zip`, `any`, `sum`, `collect`, `into_iter`
- **Collections** — `HashMap` with the Entry API, `VecDeque` for BFS, `BinaryHeap` for A\*
- **`serde`** — derive macros for JSON, `#[serde(skip)]` for transient fields
- **`reqwest`** — blocking HTTP client, JSON request/response bodies, custom User-Agent
- **Async tasks and channels** — `tokio::spawn`, `mpsc`, `oneshot`, and `async`/`await` for actor-style agents
- **C ABI and Python interop** — `cdylib`, `extern "C"`, `#[no_mangle]`, and `ctypes`
- **`include_str!`** — compile-time asset embedding for self-contained binaries
- **`OnceLock`** — thread-safe lazy initialization of shared global data
- **Unsafe FFI** — `extern "C"` declarations, raw pointer manipulation, `catch_unwind`
- **The `Drop` trait** — RAII resource management for native handles
- **The Cargo workspace** — organizing multiple related crates with shared dependency resolution

## Where to Go from Here

This book deliberately covers a wide range of techniques. Here are the directions most worth pursuing, depending on your goals:

**If you want to scale up NLP**: Combine the `fasttag`, `entities`, and `categorize` crates into a unified pipeline crate with a single `analyze(text: &str) -> DocumentAnalysis` entry point. Add sentiment analysis using a keyword polarity table. Add coreference resolution — tracking that "he", "the CEO", and "Tim Cook" all refer to the same entity. These extensions require no new Rust concepts, only more linguistic data.

**If you want to do serious machine learning**: The `neural` crate implements the fundamental algorithm, but production deep learning in Rust belongs to [candle](https://github.com/huggingface/candle) from Hugging Face. Candle provides GPU-accelerated tensor operations, pre-trained models, and the same API discipline we practiced here — strong typing, `Result`-based error handling, and zero-cost abstractions. The Rust ML ecosystem is young but growing fast.

**If you want to build AI services**: Wrap your crates in an [Axum](https://github.com/tokio-rs/axum) web server to expose them as REST APIs. Axum is async, ergonomic, and type-safe — your `SparqlError` and `OllamaError` types translate naturally to HTTP status codes. To handle concurrent requests without blocking, switch `ollamaclient` and `sparqlclient` from `reqwest::blocking` to the async `reqwest::Client` and add a `tokio` runtime. Merely adding a runtime around the existing blocking clients is not enough. The jump from command-line tools to production services is smaller than it looks.

**If you want to go deeper with LLMs**: The `ollamaclient` crate covers basic completions. Ollama also supports streaming responses, embedding generation, and tool/function calling. Embedding generation is particularly important for Retrieval-Augmented Generation (RAG) — storing document embeddings in a vector database and retrieving the most semantically similar documents before sending a query to the LLM. See my book [Ollama in Action](https://leanpub.com/ollama) for comprehensive coverage of all these patterns in Rust and Python.

**If you want to explore neural-symbolic AI**: The `symbolic-math` and `neural` crates represent the two poles of an exciting research direction. Neural networks perceive and generalize; symbolic systems reason and verify. Modern work like AlphaCode, AlphaProof, and various theorem-proving systems combines both: a neural backbone generates candidate solutions, a symbolic verifier checks them for correctness, and the cycle repeats. Building even simple hybrid systems — where the LLM generates a candidate answer and a symbolic rule system validates it — is within reach with the tools in this book.

**If you want to contribute back**: Every crate in this workspace is Apache 2 licensed. If you add a useful feature — a better heuristic for the POS tagger, a new entity category, an async variant of the Ollama client — please consider submitting a pull request to the GitHub repository. Open source AI tooling benefits enormously from practitioners who have actually used the tools and know what is missing.

## Thank You

Thank you for reading this book. I hope the examples have given you both practical tools and a solid understanding of how Rust's type system and ownership model apply to AI programming. The techniques in this book — classical algorithms, probabilistic reasoning, symbolic computation, LLM integration — are not competitors. They are complementary layers, each suited to different problems, and the most effective AI engineers know when to use each one.

The future of AI is not a single giant model that replaces everything. It is a thoughtful composition of tools: lightweight classifiers for high-volume filtering, knowledge graphs for verified facts, LLMs for language generation and generalization, symbolic engines for exact reasoning, and fast compiled code — like Rust — to hold all the pieces together efficiently.

You now know how to build all of those pieces. Go build something great.

Happy coding!
