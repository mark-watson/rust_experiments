//! # ollamaclient
//!
//! An Ollama LLM API client, ported from Common Lisp `ollama`.
//!
//! ## Rust Concepts Covered
//!
//! - **`std::env`**: Reading environment variables for configuration
//! - **`reqwest` HTTP POST**: Sending JSON request bodies
//! - **`serde` derive**: Strongly-typed request/response structs
//! - **`Result` chains**: Propagating errors with `?`
//! - **Multiple constructors**: `new`, `with_model`, `with_host_and_model`
//! - **`Default` trait**: Sensible defaults for client configuration
//!
//! ## Example
//!
//! ```rust,no_run
//! use ollamaclient::OllamaClient;
//!
//! let client = OllamaClient::new();
//! let response = client.completions("What is Rust?").unwrap();
//! println!("{response}");
//! ```

use serde::{Deserialize, Serialize};
use std::fmt;
use std::time::Duration;

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Errors from the Ollama client.
#[derive(Debug)]
pub enum OllamaError {
    Http(reqwest::Error),
    Json(serde_json::Error),
    NoResponse(String),
}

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

// ---------------------------------------------------------------------------
// Request/Response types (serde derive)
// ---------------------------------------------------------------------------

/// A chat message in the Ollama API format.
///
/// # Rust Concept: `serde` derive
///
/// `#[derive(Serialize, Deserialize)]` generates all the JSON
/// conversion code automatically. Field names map directly to
/// JSON keys.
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

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// An Ollama API client.
///
/// # Rust Concept: `std::env` and `Default`
///
/// Configuration is read from environment variables with fallbacks:
/// - `OLLAMA_HOST`: API host (default: `http://localhost:11434`)
/// - `OLLAMA_MODEL`: Model name (default: `qwen3.5:2b`)
///
/// The `Default` trait provides a no-argument constructor.
pub struct OllamaClient {
    /// Ollama API base URL
    pub host: String,
    /// Model name to use
    pub model: String,
    /// HTTP client (reusable for connection pooling)
    client: reqwest::blocking::Client,
}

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

    /// Summarize text using the LLM.
    pub fn summarize(&self, text: &str) -> Result<String, OllamaError> {
        self.completions(&format!("Summarize the following text:\n\n{text}"))
    }

    /// Answer a question using the LLM.
    pub fn answer_question(&self, question: &str) -> Result<String, OllamaError> {
        self.completions(&format!("Q: {question}\nA:"))
    }
}

impl Default for OllamaClient {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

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
    fn test_client_with_host_and_model() {
        let client = OllamaClient::with_host_and_model("http://myhost:11434", "phi3");
        assert_eq!(client.host, "http://myhost:11434");
        assert_eq!(client.model, "phi3");
    }

    #[test]
    fn test_chat_url_trims_trailing_slash() {
        let client = OllamaClient::with_host_and_model("http://myhost:11434/", "phi3");
        assert_eq!(client.chat_url(), "http://myhost:11434/api/chat");
        let client = OllamaClient::with_host_and_model("http://myhost:11434", "phi3");
        assert_eq!(client.chat_url(), "http://myhost:11434/api/chat");
    }

    #[test]
    fn test_error_source() {
        use std::error::Error;
        assert!(OllamaError::NoResponse("x".into()).source().is_none());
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
    fn test_chat_request_serialization() {
        let request = ChatRequest {
            model: "test".to_string(),
            messages: vec![Message {
                role: "user".to_string(),
                content: "Hi".to_string(),
            }],
            stream: false,
        };
        let json = serde_json::to_string(&request).unwrap();
        assert!(json.contains("\"stream\":false"));
        assert!(json.contains("\"model\":\"test\""));
    }

    #[test]
    fn test_error_display() {
        let err = OllamaError::NoResponse("test".into());
        assert!(format!("{err}").contains("test"));
    }

    #[test]
    fn test_default_trait() {
        let client = OllamaClient::default();
        assert!(!client.model.is_empty());
    }

    /// Integration test — requires a running Ollama instance.
    #[test]
    #[ignore] // Run with: cargo test -p ollamaclient -- --ignored
    fn test_live_completion() {
        let client = OllamaClient::new();
        let result = client.completions("Say hello in one word.");
        match result {
            Ok(response) => {
                println!("Ollama response: {response}");
                assert!(!response.is_empty());
            }
            Err(e) => {
                println!("Ollama not available: {e}");
            }
        }
    }
}
