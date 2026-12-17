# Cover Material, Copyright, and License

Copyright 2026 Mark Watson. The book text is licensed under the [Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International license](https://creativecommons.org/licenses/by-nc-nd/4.0/). The example code is licensed under Apache 2.0; see the repository's `LICENSE` file.

This eBook will be updated occasionally, so check my [Leanpub author page](https://leanpub.com/u/markwatson) for updates.

Please visit [my website](http://markwatson.com) and follow me on social media.

# Preface

This book is intended, dear reader, to show you a variety of practical AI techniques implemented in Rust. I have tried to learn Rust a few times, and this book is my most recent attempt by implementing a selection of problems. Every example here is a working crate inside a Cargo workspace — you can build, test, and modify them as you read. The projects are ported from my earlier Common Lisp and Java AI codebases, so if you have read my other books you will recognize the algorithms. What is new here is the Rust implementation: ownership, borrowing, traits, and the rich type system that make Rust programs both fast and safe.

This is a short book. I expect most readers to work through it in three to four hours, experimenting with the examples as they go. If you already have experience with Rust and with the AI techniques covered, you can enjoy this book in about two hours by focusing on the parts that interest you.

Each chapter is largely self-contained. You do not need to read them in order. The NLP chapters (stringutils → texttoken → fasttag → entities → categorize) follow the stages of a classic pipeline and reuse the same ideas, although each crate implements its own tokenization and normalization.

{class: tip}
I try to update my books a few times a year so when purchasing on Leanpub please indicate that you want to be notified when new editions are available. Updates to new editions are free for my Leanpub books. All of my Leanpub books are free to read online.

My career developing AI applications and tools began in 1982. Until the advent of breakthroughs in deep learning around 2010 most of my development work was in Common Lisp, Java, and C++. I now work in a variety of languages including Python, TypeScript, Swift, Haskell, Rust, and Common Lisp. Rust is an excellent choice for AI development: it brings zero-cost abstractions, memory safety without a garbage collector, fearless concurrency, and a modern package ecosystem via Cargo and crates.io. Almost all examples in this book are command-line programs with no GUI or web framework required; one chapter builds native macOS desktop apps with WebKit, and another calls Rust from Python.

Why Rust? Rust's ownership model and borrow checker eliminate entire classes of bugs at compile time — no null pointer dereferences, no data races, no use-after-free. The `Result<T, E>` type forces you to handle errors explicitly, which makes AI code that calls external APIs or parses untrusted data much more reliable. The Cargo build system and crates.io ecosystem give you access to high-quality libraries like `reqwest` for HTTP, `serde` for serialization, and `rand` for random number generation. Rust compiles to native code and runs as fast as C or C++, which matters for compute-intensive AI algorithms.

## What You Will Learn

This book covers a wide range of AI topics, each implemented as a standalone Rust crate:

- **Text processing and NLP**: Tokenization, part-of-speech tagging, named entity recognition, text categorization and extractive summarization
- **Classic AI algorithms**: Graph search (BFS and DFS), genetic algorithms, backpropagation neural networks
- **LLM integration**: Calling local Ollama models from Rust, querying SPARQL endpoints for knowledge graphs, building an AI-powered knowledge base navigator with the Gemini API
- **Agent coordination**: Five role-specific LLM agents with private mailboxes, broadcast and direct messages, and bounded personal memory
- **Additional topics**: Probability and Bayesian inference, symbolic mathematics, calling Rust from Python, native macOS desktop interfaces

## About the Author

I have written over 20 books, I have over 50 US patents, and I have worked at interesting companies like Google, Capital One, SAIC, Mind AI, and others. You can read all of my recent books (including this book) for free on my Leanpub author's page [https://leanpub.com/u/markwatson](https://leanpub.com/u/markwatson). Please also visit my personal web site [https://markwatson.com](https://markwatson.com). If I had to summarize my career the short take would be that I have had a lot of fun and enjoyed my work. I hope that what you learn here will be both enjoyable and help you in your work.

If you would like to support my work please consider purchasing my books on [Leanpub](https://leanpub.com/u/markwatson) and star my git repositories that you find useful on [GitHub](https://github.com/mark-watson?tab=repositories&q=&type=public). You can also interact with me on social media on [Mastodon](https://mastodon.social/@mark_watson) and [Twitter](https://twitter.com/mark_l_watson).

## Using the Example Code

The example code that I have written for this book is Apache 2 licensed so feel free to reuse it. I also use several existing open source crates that use liberal-use licenses (check the Cargo.toml files for applicability in your projects).

The examples for this book (and the entire book manuscript) live together in the `rust_experiments` repository. If you received only the manuscript files, ask the author for the test-reader archive. Most projects are members of the Cargo workspace at the repository root. The **five-ai-friends** example is a standalone workspace, so build and test it from its directory as described in its chapter. From the repository root you can build and test the main workspace:

```bash
# Build the main workspace
cargo build

# Run its tests
cargo test

# Run tests for a single crate
cargo test -p ollamaclient

# Run integration tests (require network/services)
cargo test -- --ignored

# Generate documentation
cargo doc --open
```

A few of the examples use external services. The **ollamaclient** crate requires a running [Ollama](https://ollama.com) server. The **sparqlclient** crate queries the public DBpedia and Wikidata SPARQL endpoints. The **knowledge-base-navigator** requires a Google API key for the Gemini API. The **five-ai-friends** crate requires a Fireworks API key. The workspace also contains two service-dependent crates that are not covered by chapters: **openaiclient** requires an `OPENAI_API_KEY`, and **lightpanda** requires the Lightpanda executable. If you don't want to set up these services, I still hope that you enjoy reading the sample code and example output.

## Acknowledgements

I would like to thank my wife Carol Watson who edits all of my books.

This picture shows me and my wife Carol who helps me with book production.

{width: "50%"}
![Mark and Carol Watson](resources/MarkandCarol.jpeg)
