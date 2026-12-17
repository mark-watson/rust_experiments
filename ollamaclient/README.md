# ollamaclient

An Ollama LLM API client, ported from Common Lisp `ollama`.

## Rust Concepts Covered

| Concept | Where |
|---------|-------|
| `std::env::var()` | Reading `OLLAMA_HOST`, `OLLAMA_MODEL` env vars |
| `reqwest` POST | Sending JSON body to Ollama API |
| `serde` derive | `Message`, `ChatRequest`, `ChatResponse` structs |
| Custom error enum | `OllamaError` with Http, Json, NoResponse variants |
| `From` trait | Error conversion for `?` operator |
| `Default` trait | `OllamaClient::default()` constructor |
| Builder methods | `with_model()`, `with_host_and_model()` |

## API

| Function | Description |
|----------|-------------|
| `OllamaClient::new()` | Create client (reads env vars) |
| `OllamaClient::with_model(model)` | Create with specific model |
| `client.completions(prompt)` | Chat completion → `String` |
| `client.completions_with_system(sys, user)` | With system prompt |
| `client.summarize(text)` | Summarize text via LLM |
| `client.answer_question(question)` | Q&A via LLM |

## Configuration

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama API URL |
| `OLLAMA_MODEL` | `qwen3.5:2b` | Model to use |

## Build & Test

```bash
# Unit tests (offline)
cargo test -p ollamaclient

# Integration tests (requires running Ollama)
cargo test -p ollamaclient -- --ignored
```

## Example

```rust,no_run
use ollamaclient::OllamaClient;

let client = OllamaClient::new();
let response = client.completions("What is Rust?").unwrap();
println!("{response}");
```

Run the full example (requires a running Ollama server):

```bash
cargo run --example ollamaclient-example
```

Set a custom model:

```bash
OLLAMA_MODEL=llama3.2 cargo run --example ollamaclient-example
```

## Source

Ported from [loving-common-lisp/src/ollama](https://github.com/mark-watson/loving-common-lisp).

## License

Copyright Mark Watson. Apache 2 License.
