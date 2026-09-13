//! # openaiclient
//!
//! An OpenAI API client for chat completions and tool use (function calling).
//!
//! ## Example
//!
//! ```rust,no_run
//! use openaiclient::OpenAiClient;
//!
//! let client = OpenAiClient::new();
//! let response = client.completions("What is Rust?").unwrap();
//! println!("{response}");
//! ```

use serde::{Deserialize, Serialize};
use std::fmt;

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub enum OpenAiError {
    Http(reqwest::Error),
    Json(serde_json::Error),
    Api(String),
}

impl fmt::Display for OpenAiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OpenAiError::Http(e) => write!(f, "HTTP error: {e}"),
            OpenAiError::Json(e) => write!(f, "JSON error: {e}"),
            OpenAiError::Api(msg) => write!(f, "API error: {msg}"),
        }
    }
}

impl std::error::Error for OpenAiError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            OpenAiError::Http(e) => Some(e),
            OpenAiError::Json(e) => Some(e),
            OpenAiError::Api(_) => None,
        }
    }
}

impl From<reqwest::Error> for OpenAiError {
    fn from(err: reqwest::Error) -> Self {
        OpenAiError::Http(err)
    }
}

impl From<serde_json::Error> for OpenAiError {
    fn from(err: serde_json::Error) -> Self {
        OpenAiError::Json(err)
    }
}

// ---------------------------------------------------------------------------
// Request/Response types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn user(content: &str) -> Self {
        Message {
            role: "user".into(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn assistant(content: &str) -> Self {
        Message {
            role: "assistant".into(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn tool(tool_call_id: &str, content: &str) -> Self {
        Message {
            role: "tool".into(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String, // JSON string
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tool {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: ToolFunction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolFunction {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
}

#[derive(Debug, Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<Tool>>,
}

#[derive(Debug, Deserialize)]
pub struct ChatResponse {
    #[serde(default)]
    pub choices: Vec<ChatChoice>,
    #[serde(default)]
    pub error: Option<ApiError>,
}

#[derive(Debug, Deserialize)]
pub struct ApiError {
    pub message: String,
}

#[derive(Debug, Deserialize)]
pub struct ChatChoice {
    pub message: Option<Message>,
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

pub struct OpenAiClient {
    pub model: String,
    pub base_url: String,
    api_key: String,
    client: reqwest::blocking::Client,
}

impl OpenAiClient {
    /// Create a new client. Reads `OPENAI_API_KEY` from the environment.
    pub fn new() -> Self {
        let api_key = std::env::var("OPENAI_API_KEY").unwrap_or_else(|_| "sk-no-key".to_string());
        let model = std::env::var("OPENAI_MODEL").unwrap_or_else(|_| "gpt-4o-mini".to_string());
        let base_url = std::env::var("OPENAI_BASE_URL")
            .unwrap_or_else(|_| "https://api.openai.com".to_string());

        Self {
            model,
            base_url,
            api_key,
            client: reqwest::blocking::Client::builder()
                .timeout(std::time::Duration::from_secs(60))
                .build()
                .expect("Failed to build HTTP client"),
        }
    }

    /// Create a client with a specific model.
    pub fn with_model(model: &str) -> Self {
        let mut client = Self::new();
        client.model = model.into();
        client
    }

    /// Send a chat completion request.
    pub fn completions(&self, prompt: &str) -> Result<String, OpenAiError> {
        let messages = vec![Message::user(prompt)];
        self.chat(&messages, None)
    }

    /// Send a completion with tools (function calling).
    pub fn completions_with_tools(
        &self,
        prompt: &str,
        tools: &[Tool],
    ) -> Result<ChatResponse, OpenAiError> {
        let messages = vec![Message::user(prompt)];
        self.post_chat(&messages, Some(tools))
    }

    /// Send a multi-message chat (for follow-ups with tool results).
    pub fn chat(
        &self,
        messages: &[Message],
        tools: Option<&[Tool]>,
    ) -> Result<String, OpenAiError> {
        let response = self.post_chat(messages, tools)?;
        content_or_error(&response)
    }

    /// Low-level post to the chat endpoint, returning the full response
    /// so callers can inspect `tool_calls`.
    pub fn post_chat(
        &self,
        messages: &[Message],
        tools: Option<&[Tool]>,
    ) -> Result<ChatResponse, OpenAiError> {
        let request = ChatRequest {
            model: self.model.clone(),
            messages: messages.to_vec(),
            tools: tools.map(|t| t.to_vec()),
        };

        let url = format!(
            "{}/v1/chat/completions",
            self.base_url.trim_end_matches('/')
        );
        let response = self
            .client
            .post(url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .json(&request)
            .send()?;

        let status = response.status();
        let body = response.text()?;

        if !status.is_success() {
            return Err(OpenAiError::Api(format!("HTTP {status}: {body}")));
        }

        Ok(serde_json::from_str(&body)?)
    }
}

impl Default for OpenAiClient {
    fn default() -> Self {
        Self::new()
    }
}

/// Extract the first choice's content, surfacing API errors first.
///
/// Split out from [`OpenAiClient::chat`] so the precedence is unit-testable
/// without network access.
fn content_or_error(response: &ChatResponse) -> Result<String, OpenAiError> {
    if let Some(err) = &response.error {
        return Err(OpenAiError::Api(err.message.clone()));
    }
    Ok(response
        .choices
        .first()
        .and_then(|c| c.message.as_ref())
        .and_then(|m| m.content.as_deref())
        .unwrap_or_default()
        .to_string())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_client_creation() {
        let client = OpenAiClient::new();
        assert!(!client.model.is_empty());
    }

    #[test]
    fn test_client_with_model() {
        let client = OpenAiClient::with_model("gpt-4o");
        assert_eq!(client.model, "gpt-4o");
    }

    #[test]
    fn test_message_user() {
        let msg = Message::user("Hello");
        assert_eq!(msg.role, "user");
        assert_eq!(msg.content.unwrap(), "Hello");
    }

    #[test]
    fn test_message_tool() {
        let msg = Message::tool("call_123", r#"{"temp": 22}"#);
        assert_eq!(msg.role, "tool");
        assert_eq!(msg.tool_call_id.unwrap(), "call_123");
    }

    #[test]
    fn test_message_serialization() {
        let msg = Message::user("Hi");
        let json = serde_json::to_string(&msg).unwrap();
        assert!(json.contains("\"role\":\"user\""));
        assert!(json.contains("\"content\":\"Hi\""));
    }

    #[test]
    fn test_message_tool_serialization() {
        let msg = Message::tool("call_x", "{}");
        let json = serde_json::to_string(&msg).unwrap();
        assert!(json.contains("\"role\":\"tool\""));
        assert!(json.contains("\"tool_call_id\":\"call_x\""));
    }

    #[test]
    fn test_tool_serialization() {
        let tool = Tool {
            tool_type: "function".into(),
            function: ToolFunction {
                name: "get_weather".into(),
                description: "Get weather".into(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" }
                    }
                }),
            },
        };
        let json = serde_json::to_string(&tool).unwrap();
        assert!(json.contains("\"type\":\"function\""));
        assert!(json.contains("\"name\":\"get_weather\""));
    }

    #[test]
    fn test_tool_call_deserialization() {
        let json = r#"{
            "id": "call_abc",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": "{\"city\":\"Paris\"}"
            }
        }"#;
        let call: ToolCall = serde_json::from_str(json).unwrap();
        assert_eq!(call.id, "call_abc");
        assert_eq!(call.function.name, "get_weather");
    }

    #[test]
    fn test_chat_response_deserialization() {
        let json = r#"{
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "Hello!"
                }
            }]
        }"#;
        let resp: ChatResponse = serde_json::from_str(json).unwrap();
        let content = resp.choices[0]
            .message
            .as_ref()
            .and_then(|m| m.content.as_deref());
        assert_eq!(content, Some("Hello!"));
    }

    #[test]
    fn test_content_or_error_prefers_api_error() {
        let resp: ChatResponse = serde_json::from_str(
            r#"{"choices": [{"message": {"role": "assistant", "content": "Hi"}}],
                "error": {"message": "quota exceeded"}}"#,
        )
        .unwrap();
        let err = content_or_error(&resp).unwrap_err();
        assert!(format!("{err}").contains("quota exceeded"));
    }

    #[test]
    fn test_content_or_error_empty_choices() {
        let resp: ChatResponse = serde_json::from_str(r#"{"error": null}"#).unwrap();
        assert_eq!(content_or_error(&resp).unwrap(), "");
    }

    #[test]
    fn test_error_source() {
        use std::error::Error;
        assert!(OpenAiError::Api("x".into()).source().is_none());
    }

    /// Integration test — requires OPENAI_API_KEY in environment.
    #[test]
    #[ignore]
    fn test_live_completion() {
        let client = OpenAiClient::new();
        match client.completions("Say hello in one word.") {
            Ok(response) => {
                println!("OpenAI response: {response}");
                assert!(!response.is_empty());
            }
            Err(e) => println!("OpenAI not available: {e}"),
        }
    }
}
