# Book Wrap-up

We have covered a lot of ground in this book, from low-level string processing through NLP pipelines, classic AI algorithms, neural networks, LLM integration, and knowledge representation. Let me briefly review what we built and suggest directions for further exploration.

## What We Built

Each crate in the workspace is a self-contained project that you can extend and reuse:

| Crate | What It Does |
|-------|-------------|
| **stringutils** | String helper functions, demonstrating `&str` vs `String` and `Result<T, E>` |
| **texttoken** | Text tokenization with iterators and the builder pattern |
| **fasttag** | A Brill-style part-of-speech tagger using `include_str!` and `OnceLock` |
| **entities** | Dictionary-based named entity recognition with `HashMap` and embedded data |
| **categorize** | Text categorization and extractive summarization with closures and scoring |
| **mazesearch** | BFS and DFS graph search using traits and `VecDeque` |
| **genetic** | A genetic algorithm framework with closures and `rand` |
| **neural** | A backpropagation neural network with `serde` serialization |
| **sparqlclient** | A SPARQL endpoint client for DBpedia and Wikidata |
| **ollamaclient** | An Ollama LLM API client with `reqwest` and custom error types |
| **knowledge-base-navigator** | An AI-powered entity explorer using the Gemini API |
| **Karpathy_MicroGPT** | A from-scratch GPT with scalar autograd, inspired by Karpathy's micrograd |

These crates form a reusable toolkit. For example, you could combine the **entities** and **categorize** crates with the **ollamaclient** crate to build an NLP pipeline that extracts entities from text, categorizes the content, and then uses a local LLM to generate a summary.

## Rust Concepts We Practiced

Across the projects in this book we practiced many core Rust concepts:

- **Ownership and borrowing** (`&str` vs `String`, references, lifetimes)
- **Error handling** with `Result<T, E>`, the `?` operator, and custom error enums
- **Traits** for polymorphism and shared behavior
- **Closures** and the `Fn` traits
- **Structs and enums** with `#[derive]` macros
- **`HashMap`** and **`VecDeque`** from the standard library
- **`serde`** for automatic JSON serialization and deserialization
- **`reqwest`** for HTTP client operations
- **`include_str!`** for compile-time data embedding
- **`OnceLock`** for thread-safe lazy initialization
- **`cargo test`** and the `#[cfg(test)]` testing pattern
- **The Cargo workspace** for organizing multi-crate projects

## Where to Go from Here

If you would like to continue your Rust AI journey, here are some directions:

- **Async Rust**: The `ollamaclient` and `sparqlclient` crates use blocking HTTP calls. Converting them to async with `tokio` and `reqwest`'s async API would improve throughput for batch processing and concurrent requests.
- **Larger models**: The **Karpathy_MicroGPT** crate implements a minimal transformer. For production-scale inference, look at [candle](https://github.com/huggingface/candle) from Hugging Face, which provides GPU-accelerated tensor operations in pure Rust.
- **More Ollama features**: The `ollamaclient` crate covers basic completions. Ollama also supports streaming responses, embeddings, and tool calling. See my book [Ollama in Action](https://leanpub.com/ollama-in-action) for comprehensive coverage.
- **Web services**: Wrap your crates in an [Axum](https://github.com/tokio-rs/axum) or [Actix](https://actix.rs) web server to expose your NLP pipeline and LLM capabilities as REST APIs.
- **Deeper NLP**: Combine the **fasttag**, **entities**, and **categorize** crates into a unified NLP pipeline crate, and add dependency parsing or sentiment analysis.

## Thank You

Thank you for reading this book. I hope the examples have given you both practical tools and a solid understanding of how Rust's type system and ownership model apply to AI programming. If you found this book useful, please consider leaving a review on Leanpub and sharing it with colleagues who are interested in Rust or AI.

Happy coding!

