# Using Local LLMs with Ollama

The dominant narrative around large language models assumes you must send your data to a cloud service — paying per token, accepting latency, and trusting a third party with your information. For many real-world applications, that model is the wrong choice. Consider a legal firm analyzing confidential client documents, a hospital summarizing sensitive patient records, a defense contractor processing classified materials, or simply a developer who wants to experiment without incurring costs. For all of these, running language models locally is not just preferable — it may be mandatory.

The landscape of local LLM inference changed dramatically in 2023, when **Ollama** made it trivially easy to download and run quantized models on consumer hardware. Quantization compresses model weights from 16-bit or 32-bit floats to 4-bit or 8-bit integers, reducing memory requirements by 4–8x with modest accuracy loss. A 7-billion-parameter model that would require 14 GB of 16-bit weights can run in 4 GB with 4-bit quantization — fitting comfortably in the VRAM of a mid-range GPU or the unified memory of an Apple Silicon MacBook.

Ollama manages the entire local model lifecycle: downloading quantized weights from a model registry, loading them into GPU memory, serving them through a REST API that mirrors the OpenAI chat format, and automatically unloading models when memory is needed. From a Rust client perspective, calling Ollama looks almost identical to calling OpenAI's API — the same JSON message format, the same request structure, just a different URL.

In this chapter we build a Rust client library for Ollama with a clean, typed API and idiomatic error handling. We also learn several patterns that appear in any Rust application that calls external HTTP services: custom error enums, `serde` derive macros for JSON, `reqwest` for HTTP, and environment variables for configuration.

If you want to go deeper into Ollama — including tool use, agents, Retrieval-Augmented Generation (RAG), embeddings, and multi-model pipelines — see my book [Ollama in Action](https://leanpub.com/ollama).

The source code for this chapter is in the **ollamaclient** crate.


## Installing Ollama

Ollama is available for macOS, Linux, and Windows. On macOS:

```bash
brew install ollama
```

Or download the installer from [ollama.com](https://ollama.com). After installation, start the Ollama service:

```bash
ollama serve
```

This starts a local server on port 11434 in the foreground. Leave that terminal open while you run the examples. On macOS, `brew services start ollama` starts the service in the background instead.


## Downloading and Running Models

Ollama uses a Docker-like model for pulling and running models. To download a model:

```bash
ollama pull qwen3.5:2b
```

This downloads the chapter's default model, Qwen3.5 2B, quantized to about 3 GB. You can interact with it immediately from the command line:

```bash
ollama run qwen3.5:2b "What is the capital of France?"
```

Some recommended models to start with:

| Model | Size | Strengths |
|-------|------|-----------|
| llama3.2 | 2 GB | Fast, good general purpose |
| gemma3:4b | 3 GB | Google's small model, strong reasoning |
| qwen3.5:2b | ~3 GB | Lightweight and fast; this chapter's default model |
| deepseek-r1:7b | 4.7 GB | Strong reasoning with explicit chain-of-thought |


## Crate Dependencies

The **ollamaclient** crate uses three external dependencies:

```toml
[dependencies]
reqwest = { version = "0.12", features = ["blocking", "json"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
```

The `reqwest` crate handles HTTP communication. We use the `blocking` feature because a synchronous client is simpler for a library — callers can wrap it in async themselves if needed. The `json` feature lets us send and receive JSON bodies directly from structs. The `serde` and `serde_json` crates handle serialization and deserialization, turning Rust structs into JSON and back again with a single `#[derive]` annotation.


## Custom Error Type

Good Rust libraries define their own error types so callers can match on specific failure modes. Our `OllamaError` enum has three variants:

```rust
/// Errors from the Ollama client.
#[derive(Debug)]
pub enum OllamaError {
    Http(reqwest::Error),
    Json(serde_json::Error),
    NoResponse(String),
}
```

`Http` wraps network errors from `reqwest`, `Json` wraps serialization failures from `serde_json`, and `NoResponse` covers the case where the API returns a valid HTTP response but with no message content.

To make the `?` operator work seamlessly, we implement `From<T>` for each upstream error type:

```rust
impl From<reqwest::Error> for OllamaError {
    fn from(err: reqwest::Error) -> Self {
        OllamaError::Http(err)
    }
}

impl From<serde_json::Error> for OllamaError {
    fn from(err: serde_json::Error) -> Self {
        OllamaError::Json(err)
    }
}
```

With these conversions in place, any function returning `Result<T, OllamaError>` can use `?` on `reqwest` and `serde_json` calls, and the errors are automatically wrapped. This is a pattern you will see throughout Rust codebases — it replaces the try/catch blocks found in languages like Java and TypeScript.

We also implement the standard `Display` and `Error` traits so our errors work well with any error-handling framework. `Display` controls what `{e}` prints. For HTTP errors we print the whole chain of underlying causes, because `reqwest`'s top-level message ("error sending request for url ...") rarely says *why* the request failed. The reason, such as "Connection refused" when Ollama isn't running, is found by following `source()` down the chain. `Error::source` is how one error exposes the error that caused it:

```rust
impl fmt::Display for OllamaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OllamaError::Http(e) => {
                write!(f, "HTTP error: ")?;
                write_with_causes(f, e)
            }
            OllamaError::Json(e) => write!(f, "JSON error: {e}"),
            OllamaError::NoResponse(msg) => write!(f, "No response: {msg}"),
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

impl std::error::Error for OllamaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            OllamaError::Http(e) => Some(e),
            OllamaError::Json(e) => Some(e),
            OllamaError::NoResponse(_) => None,
        }
    }
}
```


## Request and Response Types

The Ollama chat API expects JSON with a model name, a list of messages, and a stream flag. We define Rust structs that map directly to this JSON format using `serde` derive macros:

```rust
/// A chat message in the Ollama API format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

/// Request body for the Ollama chat API.
#[derive(Debug, Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<Message>,
    stream: bool,
}

/// Response from the Ollama chat API.
#[derive(Debug, Deserialize)]
struct ChatResponse {
    message: Option<Message>,
}
```

`#[derive(Serialize)]` generates the code to convert a struct into JSON. `#[derive(Deserialize)]` generates the code to parse JSON back into a struct. The field names map directly to JSON keys. Note that `Message` is public (callers may want to build their own message lists) while `ChatRequest` and `ChatResponse` are private implementation details.


## The OllamaClient

The client struct holds the API host URL, the model name, and a reusable HTTP client for connection pooling:

```rust
pub struct OllamaClient {
    /// Ollama API base URL
    pub host: String,
    /// Model name to use
    pub model: String,
    /// HTTP client (reusable for connection pooling)
    client: reqwest::blocking::Client,
}
```

### Configuration with Environment Variables

The constructor reads configuration from environment variables with sensible defaults:

```rust
impl OllamaClient {
    /// Create a new client with default settings.
    ///
    /// Reads configuration from environment variables:
    /// - `OLLAMA_HOST` (default: `http://localhost:11434`)
    /// - `OLLAMA_MODEL` (default: `qwen3.5:2b`)
    pub fn new() -> Self {
        let host =
            std::env::var("OLLAMA_HOST").unwrap_or_else(|_| "http://localhost:11434".to_string());
        let model = std::env::var("OLLAMA_MODEL").unwrap_or_else(|_| "qwen3.5:2b".to_string());

        Self {
            host,
            model,
            client: Self::build_http_client(),
        }
    }
}
```

The default model, `qwen3.5:2b`, is small enough to run on almost any laptop. `std::env::var()` returns a `Result<String, VarError>`. The `unwrap_or_else` method converts a missing variable into a default value without panicking. This pattern — environment variables with defaults — is common in Rust applications that need to work both in development and in deployed environments.

We also provide additional constructors for common configuration scenarios, plus two small private helpers:

```rust
/// Create a client with a specific model.
pub fn with_model(model: &str) -> Self {
    let mut client = Self::new();
    client.model = model.to_string();
    client
}

/// Create a client with a specific host and model.
pub fn with_host_and_model(host: &str, model: &str) -> Self {
    Self {
        host: host.to_string(),
        model: model.to_string(),
        client: Self::build_http_client(),
    }
}

fn build_http_client() -> reqwest::blocking::Client {
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(120))
        .build()
        .expect("Failed to build HTTP client")
}

/// Chat endpoint URL, tolerating a trailing slash on the host.
fn chat_url(&self) -> String {
    format!("{}/api/chat", self.host.trim_end_matches('/'))
}
```

And the `Default` trait, which simply delegates to `new()`:

```rust
impl Default for OllamaClient {
    fn default() -> Self {
        Self::new()
    }
}
```

`build_http_client` sets a 120-second timeout, because a small local model can take a while to answer a long prompt, and `chat_url` uses `trim_end_matches('/')` so that both `http://localhost:11434` and `http://localhost:11434/` produce a correct URL.

Implementing `Default` is good practice in Rust. It lets callers write `OllamaClient::default()` and works with generic code that requires `T: Default`.

| Configuration | Default | Environment Variable |
|--------------|---------|---------------------|
| Host URL | `http://localhost:11434` | `OLLAMA_HOST` |
| Model name | `qwen3.5:2b` | `OLLAMA_MODEL` |


### Sending Completions

The core method builds a `ChatRequest`, POSTs it to the Ollama API, and extracts the response text:

```rust
/// Send a completion request to Ollama.
///
/// # Rust Concept: `reqwest` HTTP POST
///
/// The blocking client sends a POST request with a JSON body.
/// `.json(&request)` automatically serializes the struct to JSON.
///
/// # Examples
///
/// ```rust,no_run
/// let client = ollamaclient::OllamaClient::new();
/// let response = client.completions("Hello!").unwrap();
/// ```
pub fn completions(&self, prompt: &str) -> Result<String, OllamaError> {
    let request = ChatRequest {
        model: self.model.clone(),
        messages: vec![Message {
            role: "user".to_string(),
            content: prompt.to_string(),
        }],
        stream: false,
    };

    let response: ChatResponse = self
        .client
        .post(self.chat_url())
        .json(&request)
        .send()?
        .error_for_status()?
        .json()?;

    response
        .message
        .map(|m| m.content)
        .ok_or_else(|| OllamaError::NoResponse("No message in response".into()))
}
```

Look at how much work the `?` operator does here. The `send()?` call can fail with a network error, `.error_for_status()?` turns an HTTP error status (such as 404 when the model name is wrong) into an `Err`, and `.json()?` can fail with a parse error. Both are automatically converted to `OllamaError` thanks to our `From` implementations. This is Rust's answer to exception handling — the error path is explicit in the return type but concise in the code.

The `.json(&request)` method on the `reqwest` builder automatically serializes our struct to JSON using serde. On the response side, `.json()` deserializes the JSON body into our `ChatResponse` struct. The type annotation `let response: ChatResponse` tells serde what struct to deserialize into.

The final three lines use `Option::map` to extract the content string, and `ok_or_else` to convert a missing message into an error. This functional chaining style is idiomatic Rust and avoids nested `if let` or `match` expressions.

### System Prompts and Convenience Methods

The `completions_with_system` method adds a system prompt to steer the model's behavior:

```rust
/// Send a completion with a system prompt.
///
/// The system prompt is folded into the user message rather than sent as a
/// separate `system` role, because many smaller models (e.g. qwen3.5:2b)
/// don't handle `system`-role messages and hang.
pub fn completions_with_system(
    &self,
    system_prompt: &str,
    user_prompt: &str,
) -> Result<String, OllamaError> {
    let combined = format!("<system>\n{system_prompt}\n</system>\n\n{user_prompt}");
    self.completions(&combined)
}
```

The Ollama API does accept a separate message with the role `"system"`, just like cloud APIs such as OpenAI and Gemini. In practice, though, many small local models (including the default `qwen3.5:2b`) handle a separate system message poorly — some ignore it, and some hang. So we fold the system prompt into the user message, marked off with `<system>` tags, and reuse `completions`. This keeps the method reliable across models, and it is a good example of adapting an API to the behavior of the models you actually run.

Two convenience methods wrap common use cases:

```rust
/// Summarize text using the LLM.
pub fn summarize(&self, text: &str) -> Result<String, OllamaError> {
    self.completions(&format!("Summarize the following text:\n\n{text}"))
}

/// Answer a question using the LLM.
pub fn answer_question(&self, question: &str) -> Result<String, OllamaError> {
    self.completions(&format!("Q: {question}\nA:"))
}
```

These are thin wrappers that construct specific prompt formats. The `format!` macro interpolates the `text` and `question` variables directly into the strings using Rust's `{variable}` syntax inside format strings.


## Running the Example

The `examples/example.rs` file exercises all four completion helpers:

```rust
use ollamaclient::OllamaClient;

fn main() {
    // Reads OLLAMA_HOST and OLLAMA_MODEL from the environment, with defaults.
    let client = OllamaClient::new();
    println!("Using model: {}\n", client.model);
    let mut failures = 0usize;

    println!("=== With system prompt ===");
    match client.completions_with_system(
        "You are a helpful assistant who provides concise quick answers.",
        "What is Rust?",
    ) {
        Ok(response) => println!("{response}\n"),
        Err(e) => {
            eprintln!("Error: {e}\n");
            failures += 1;
        }
    }

    println!("=== Basic completion ===");
    match client.completions("What is the capital of France?") {
        Ok(response) => println!("{response}\n"),
        Err(e) => {
            eprintln!("Error: {e}\n");
            failures += 1;
        }
    }

    println!("=== Summarize ===");
    match client.summarize(
        "Rust is a multi-paradigm, general-purpose programming language that \
         emphasizes performance, type safety, and concurrency. It enforces memory \
         safety — meaning that all references point to valid memory — without \
         requiring a garbage collector. Rust's type system is designed to be safe \
         and its ownership model guarantees memory safety and thread safety.",
    ) {
        Ok(response) => println!("{response}\n"),
        Err(e) => {
            eprintln!("Error: {e}\n");
            failures += 1;
        }
    }

    println!("=== Answer question ===");
    match client.answer_question("What is 2+2?") {
        Ok(response) => println!("{response}\n"),
        Err(e) => {
            eprintln!("Error: {e}\n");
            failures += 1;
        }
    }

    if failures == 0 {
        println!("All examples completed successfully!");
    } else {
        eprintln!("\n{failures} example request(s) failed.");
        std::process::exit(1);
    }
}
```

Run it with a local Ollama server. LLM output varies between models and between runs, so your wording will differ:

```bash
$ cargo run --example ollamaclient-example -p ollamaclient
Using model: qwen3.5:2b

=== With system prompt ===
Rust is a systems programming language focused on speed, memory safety,
and safe concurrency, achieved through its ownership model instead of a
garbage collector.

=== Basic completion ===
The capital of France is Paris.

=== Summarize ===
Rust is a general-purpose programming language focused on performance,
type safety, and concurrency. It ensures memory safety through its
ownership model without using a garbage collector.

=== Answer question ===
2+2 = 4

All examples completed successfully!
```

The example reports failure and exits with a nonzero status if any request fails. To use a different model that you have already pulled:

```bash
OLLAMA_MODEL=llama3.2 cargo run --example ollamaclient-example -p ollamaclient
```


## Testing the Crate

The test suite includes offline unit tests that verify struct construction, serialization, and error handling without requiring a running Ollama server:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_client_creation() {
        let client = OllamaClient::new();
        assert!(!client.host.is_empty());
        assert!(!client.model.is_empty());
    }

    #[test]
    fn test_client_with_model() {
        let client = OllamaClient::with_model("mistral");
        assert_eq!(client.model, "mistral");
    }

    #[test]
    fn test_message_serialization() {
        let msg = Message {
            role: "user".to_string(),
            content: "Hello".to_string(),
        };
        let json = serde_json::to_string(&msg).unwrap();
        assert!(json.contains("\"role\":\"user\""));
        assert!(json.contains("\"content\":\"Hello\""));
    }

    #[test]
    fn test_default_trait() {
        let client = OllamaClient::default();
        assert!(!client.model.is_empty());
    }
}
```

The integration test is marked `#[ignore]` so it does not run during normal `cargo test`. You can run it explicitly when you have a running Ollama server:

```bash
# Unit tests only (no server required)
cargo test -p ollamaclient

# Integration tests (requires running Ollama)
cargo test -p ollamaclient -- --ignored
```

This pattern — separating offline and online tests with `#[ignore]` — is useful for any crate that depends on external services. Your CI pipeline can run the fast offline tests on every commit, and the integration tests on a schedule or manually.


## Hardware Considerations

The amount of memory you need depends on the model size:

| Model Parameters | Quantized Size | Minimum RAM/VRAM |
|-----------------|----------------|-------------------|
| 1-3B | 1-2 GB | 8 GB RAM |
| 7-8B | 4-5 GB | 16 GB RAM |
| 14B | 8-9 GB | 16 GB RAM |
| 32-70B | 18-40 GB | 32-64 GB RAM |

On macOS with Apple Silicon (M1/M2/M3/M4), models run on the GPU using unified memory, which means your total system RAM is also your GPU memory. A MacBook with 16 GB of RAM can comfortably run 7-8B parameter models, and 32 GB or more enables larger models.

On Linux and Windows, a dedicated NVIDIA GPU with sufficient VRAM provides the best performance. Models can also run on CPU only, but inference is significantly slower.


## Wrap-up

The **ollamaclient** crate demonstrates several core Rust patterns in a compact library:

- **Custom error enums** with `From` implementations for seamless error propagation with `?`
- **`serde` derive** for automatic JSON serialization and deserialization
- **`reqwest` blocking client** for straightforward HTTP communication
- **Environment variables** with defaults via `std::env::var()` and `unwrap_or_else`
- **Multiple constructors** and the `Default` trait for flexible client construction

Running LLMs locally with Ollama gives you a private, cost-free, offline-capable alternative to cloud APIs. The main tradeoff is capability: local models are less capable than frontier cloud models with hundreds of billions of parameters. For many tasks — text summarization, question answering, code assistance, data extraction — local models perform well enough, and the privacy and cost benefits make them the better choice.

The real excitement begins when you combine the tools from this book: imagine piping documents through the **texttoken** tokenizer, extracting named entities with the **entities** crate, scoring topic relevance with **categorize**, and then using Ollama to generate a final narrative summary that weaves all the extracted information together into a coherent paragraph. Each component does what it does best — the rule-based NLP pipeline is fast and interpretable, the LLM fills in the narrative intelligence that heuristics cannot provide.

The next chapter takes the LLM integration one step further: a conversational knowledge base navigator that uses the Gemini API to identify entities in natural language queries, then retrieves encyclopedic information about those entities — a two-stage pipeline where the LLM is both the entry point and the retrieval engine.
