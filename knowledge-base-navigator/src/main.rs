//! # Knowledge Base Navigator
//!
//! An AI-powered text interface that extracts, disambiguates, and retrieves
//! encyclopedic data on entities from natural language input.
//!
//! Ported from the Common Lisp implementation in `loving-common-lisp`.
//!
//! ## Rust Concepts Covered
//!
//! - **`std::env`**: Reading the `GOOGLE_API_KEY` environment variable
//! - **`reqwest::blocking`**: Synchronous HTTP POST to the Gemini REST API
//! - **`serde` derive**: Strongly-typed request/response structs for JSON
//! - **`Result` chains**: Propagating errors with `?`
//! - **Interactive I/O**: `std::io::stdin().read_line()` for the REPL loop
//! - **String parsing**: Tokenizing user input and filtering valid indices
//!
//! ## Design
//!
//! The system follows a two-stage LLM pipeline:
//!
//! 1. **Entity Extraction & Disambiguation** — The user provides a sentence or
//!    word list. The system asks Gemini to identify encyclopedic entities and
//!    return them as a numbered list with short descriptions.
//!
//! 2. **Deep Retrieval & Relationship Mapping** — The user selects entity
//!    numbers. The system asks Gemini for detailed factual information on each
//!    selected entity and an analysis of their relationships.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::io::{self, Write};
use std::time::Duration;

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Errors from the Knowledge Base Navigator.
#[derive(Debug)]
pub enum KbnError {
    /// HTTP-level error from reqwest
    Http(reqwest::Error),
    /// JSON serialization/deserialization error
    Json(serde_json::Error),
    /// Missing API key
    MissingApiKey,
    /// The API response didn't contain usable text
    NoContent(String),
}

impl fmt::Display for KbnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KbnError::Http(e) => {
                // Include the underlying causes ("connection refused", ...),
                // which the top-level reqwest message leaves out.
                write!(f, "HTTP error: {e}")?;
                let mut cause = std::error::Error::source(e);
                while let Some(c) = cause {
                    write!(f, ": {c}")?;
                    cause = c.source();
                }
                Ok(())
            }
            KbnError::Json(e) => write!(f, "JSON error: {e}"),
            KbnError::MissingApiKey => {
                write!(f, "GOOGLE_API_KEY environment variable is not set")
            }
            KbnError::NoContent(msg) => write!(f, "No content in response: {msg}"),
        }
    }
}

impl std::error::Error for KbnError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            KbnError::Http(e) => Some(e),
            KbnError::Json(e) => Some(e),
            KbnError::MissingApiKey | KbnError::NoContent(_) => None,
        }
    }
}

impl From<reqwest::Error> for KbnError {
    fn from(err: reqwest::Error) -> Self {
        KbnError::Http(err)
    }
}

impl From<serde_json::Error> for KbnError {
    fn from(err: serde_json::Error) -> Self {
        KbnError::Json(err)
    }
}

// ---------------------------------------------------------------------------
// Gemini API request/response types
// ---------------------------------------------------------------------------

/// A single part of a Gemini content message.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Part {
    text: String,
}

/// A content block in the Gemini API (role + parts).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Content {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<String>,
    parts: Vec<Part>,
}

/// Request body for the Gemini `generateContent` endpoint.
#[derive(Debug, Serialize)]
struct GenerateContentRequest {
    contents: Vec<Content>,
}

/// A single candidate in the Gemini response.
#[derive(Debug, Deserialize)]
struct Candidate {
    content: Option<Content>,
}

/// Top-level response from the Gemini `generateContent` endpoint.
#[derive(Debug, Deserialize)]
struct GenerateContentResponse {
    candidates: Option<Vec<Candidate>>,
}

// ---------------------------------------------------------------------------
// Gemini client
// ---------------------------------------------------------------------------

/// A minimal Gemini API client using the Google AI `generateContent` REST
/// endpoint.
///
/// Configuration:
/// - `GOOGLE_API_KEY` environment variable (required)
/// - Model: `gemini-2.5-flash`
struct GeminiClient {
    api_key: String,
    model: String,
    client: reqwest::blocking::Client,
}

impl GeminiClient {
    /// Create a new client, reading `GOOGLE_API_KEY` from the environment.
    fn new() -> Result<Self, KbnError> {
        let api_key = std::env::var("GOOGLE_API_KEY").unwrap_or_default();
        Self::with_api_key(api_key)
    }

    /// Create a client from an explicit key (no environment access,
    /// so it is unit-testable without mutating process state).
    fn with_api_key(api_key: impl Into<String>) -> Result<Self, KbnError> {
        let api_key = api_key.into();
        if api_key.is_empty() {
            return Err(KbnError::MissingApiKey);
        }

        Ok(Self {
            api_key,
            model: "gemini-2.5-flash".to_string(),
            client: reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(60))
                .build()?,
        })
    }

    /// Send a user prompt to Gemini and return the text of the response.
    ///
    /// This mirrors the Common Lisp `get-gemini-chat-completion` function.
    fn chat_completion(&self, user_prompt: &str) -> Result<String, KbnError> {
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
            self.model
        );

        let request_body = GenerateContentRequest {
            contents: vec![Content {
                role: Some("user".to_string()),
                parts: vec![Part {
                    text: user_prompt.to_string(),
                }],
            }],
        };

        let response: GenerateContentResponse = self
            .client
            .post(&url)
            // Send the key in a header, not in the URL: reqwest includes the
            // URL in its error messages, which would print the key.
            .header("x-goog-api-key", &self.api_key)
            .json(&request_body)
            .send()?
            .error_for_status()?
            .json()?;

        // Extract the text from the first candidate's content.
        let text = response
            .candidates
            .as_ref()
            .and_then(|candidates| candidates.first())
            .and_then(|candidate| candidate.content.as_ref())
            .and_then(|content| content.parts.first())
            .map(|part| part.text.clone());

        text.ok_or_else(|| {
            KbnError::NoContent("Gemini API response contained no candidate text".into())
        })
    }
}

// ---------------------------------------------------------------------------
// Tokenizer utility
// ---------------------------------------------------------------------------

/// Parse a space/comma/tab-separated string into tokens.
///
/// This is the Rust equivalent of the Common Lisp `tokenize-string` function.
fn tokenize_string(input: &str) -> Vec<&str> {
    input
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .collect()
}

/// Extract positive numeric tokens from a user's input string.
///
/// Entity lists shown to the user are 1-based, so `0` is dropped along
/// with non-numeric tokens. This parser does not check the upper bound
/// against the number of entities returned by the model.
fn parse_selection_indices(input: &str) -> Vec<usize> {
    tokenize_string(input)
        .iter()
        .filter_map(|token| token.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .collect()
}

// ---------------------------------------------------------------------------
// Interactive UI
// ---------------------------------------------------------------------------

/// Print a prompt and read one line from stdin, trimmed.
///
/// Returns `None` at end of input (Ctrl-D, or the end of piped input),
/// which `read_line` signals by reading 0 bytes.
fn prompt_line(prompt: &str) -> Option<String> {
    print!("{prompt}");
    // `print!` doesn't end with a newline, so flush to show the prompt now.
    io::stdout().flush().ok()?;

    let mut buf = String::new();
    match io::stdin().read_line(&mut buf) {
        Ok(0) | Err(_) => None,
        Ok(_) => Some(buf.trim().to_string()),
    }
}

/// Main user interface loop for the Knowledge Base Navigator.
///
/// This is the Rust equivalent of the Common Lisp `kbn-ui` function.
/// It runs a two-stage LLM pipeline:
///
/// 1. Entity extraction — ask Gemini to identify entities from user text
/// 2. Deep retrieval — ask Gemini for detailed facts on selected entities
fn kbn_ui() -> Result<(), KbnError> {
    let gemini = GeminiClient::new()?;

    loop {
        println!();
        println!("============= GEMINI KNOWLEDGE BASE NAVIGATOR =============");
        println!();
        let Some(prompt) = prompt_line(
            "Enter entity names separated by space or a descriptive sentence (or type 'quit' to exit):\n> ",
        ) else {
            println!("\nGoodbye!");
            return Ok(()); // end of input
        };

        if prompt.eq_ignore_ascii_case("quit") || prompt.eq_ignore_ascii_case("q") {
            println!("Goodbye!");
            return Ok(());
        }

        if prompt.is_empty() {
            continue;
        }

        // --- Stage 1: Entity Extraction ---
        println!();
        println!("[Extracting entities using Gemini 2.5 Flash...]");

        let extract_prompt = format!(
            "Analyze the following user text: \"{prompt}\".\n\
             Identify potential encyclopedic entities (people, companies, countries, \
             cities, products, concepts, etc.) mentioned.\n\
             Categorize them if necessary. Return them as a neatly formatted numbered \
             list (1., 2., 3., etc.) with a short 1-sentence description for each.\n\
             DO NOT return any other conversational text, ONLY the numbered list so \
             the user can see their options."
        );

        let entity_list_text = match gemini.chat_completion(&extract_prompt) {
            Ok(text) => text,
            Err(e) => {
                eprintln!("\n[Error getting entity list from Gemini: {e}. Please try again.]");
                continue;
            }
        };

        println!();
        println!("--- IDENTIFIED ENTITIES ---");
        println!("{entity_list_text}");
        println!("---------------------------");

        // --- Stage 2: User Selection & Deep Retrieval ---
        let Some(selection_line) = prompt_line(
            "\nEnter the numbers of the entities you want detailed information for (space separated):\n> ",
        ) else {
            println!("\nGoodbye!");
            return Ok(()); // end of input
        };
        let indices = parse_selection_indices(&selection_line);

        if indices.is_empty() {
            println!("\n[No valid selections made. Skipping to next prompt.]");
            continue;
        }

        println!("\n[Fetching detailed facts and relationships for selected entities...]");

        let indices_str: Vec<String> = indices.iter().map(|i| i.to_string()).collect();
        let indices_joined = indices_str.join(", ");

        let detail_prompt = format!(
            "Review this numbered list of entities:\n{entity_list_text}\n\n\
             The user has specifically selected the following entity numbers from the \
             list: {indices_joined}.\n\
             Task 1: For each selected entity, generate detailed, factual, encyclopedic \
             information (like birth place, description, and relationships for people; \
             industry, net income, description, relationships for companies; and similar \
             DBpedia-level details for countries, cities, or products).\n\
             Task 2: Evaluate ALL the selected entities collectively and explicitly \
             summarize any known relationships, associations, or historical connections \
             among them.\n\
             Format the output carefully with clean section headers and bullet points."
        );

        match gemini.chat_completion(&detail_prompt) {
            Ok(details_text) => {
                println!();
                println!("{details_text}");
            }
            Err(e) => {
                eprintln!("\n[Error getting detailed information from Gemini: {e}]");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn main() {
    if let Err(e) = kbn_ui() {
        eprintln!("Fatal error: {e}");
        std::process::exit(1);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenize_basic() {
        let tokens = tokenize_string("hello world");
        assert_eq!(tokens, vec!["hello", "world"]);
    }

    #[test]
    fn test_tokenize_commas() {
        let tokens = tokenize_string("1, 2, 3");
        assert_eq!(tokens, vec!["1", "2", "3"]);
    }

    #[test]
    fn test_tokenize_mixed_separators() {
        let tokens = tokenize_string("  hello\tworld ,  foo  ");
        assert_eq!(tokens, vec!["hello", "world", "foo"]);
    }

    #[test]
    fn test_tokenize_empty() {
        let tokens = tokenize_string("");
        assert!(tokens.is_empty());
    }

    #[test]
    fn test_parse_selection_valid() {
        let indices = parse_selection_indices("1 3 5");
        assert_eq!(indices, vec![1, 3, 5]);
    }

    #[test]
    fn test_parse_selection_with_commas() {
        let indices = parse_selection_indices("1, 2, 3");
        assert_eq!(indices, vec![1, 2, 3]);
    }

    #[test]
    fn test_parse_selection_mixed_valid_invalid() {
        let indices = parse_selection_indices("1 abc 3 xyz 5");
        assert_eq!(indices, vec![1, 3, 5]);
    }

    #[test]
    fn test_parse_selection_all_invalid() {
        let indices = parse_selection_indices("abc xyz");
        assert!(indices.is_empty());
    }

    #[test]
    fn test_parse_selection_empty() {
        let indices = parse_selection_indices("");
        assert!(indices.is_empty());
    }

    #[test]
    fn test_parse_selection_drops_zero() {
        // Displayed entity lists are 1-based; 0 is never valid.
        assert_eq!(parse_selection_indices("0 2"), vec![2]);
    }

    #[test]
    fn test_client_rejects_empty_key() {
        assert!(matches!(
            GeminiClient::with_api_key(""),
            Err(KbnError::MissingApiKey)
        ));
    }

    #[test]
    fn test_client_accepts_key() {
        let client = GeminiClient::with_api_key("test-key").unwrap();
        assert_eq!(client.model, "gemini-2.5-flash");
    }

    #[test]
    fn test_error_source() {
        use std::error::Error;
        assert!(KbnError::MissingApiKey.source().is_none());
        assert!(KbnError::NoContent("x".into()).source().is_none());
    }

    #[test]
    fn test_request_serialization() {
        let request = GenerateContentRequest {
            contents: vec![Content {
                role: Some("user".to_string()),
                parts: vec![Part {
                    text: "Hello".to_string(),
                }],
            }],
        };
        let json = serde_json::to_string(&request).unwrap();
        assert!(json.contains("\"role\":\"user\""));
        assert!(json.contains("\"text\":\"Hello\""));
    }

    #[test]
    fn test_response_deserialization() {
        let json = r#"{
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{"text": "Hello back!"}]
                }
            }]
        }"#;
        let response: GenerateContentResponse = serde_json::from_str(json).unwrap();
        let text = response.candidates.unwrap()[0]
            .content
            .as_ref()
            .unwrap()
            .parts[0]
            .text
            .clone();
        assert_eq!(text, "Hello back!");
    }

    #[test]
    fn test_error_display() {
        let err = KbnError::MissingApiKey;
        assert!(format!("{err}").contains("GOOGLE_API_KEY"));

        let err = KbnError::NoContent("test".into());
        assert!(format!("{err}").contains("test"));
    }
}
