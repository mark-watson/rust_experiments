use anyhow::{Context, Result, anyhow};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;

pub const DEFAULT_MODEL: &str = "accounts/fireworks/models/deepseek-v4p1-flash-1214";
const FIREWORKS_CHAT_URL: &str = "https://api.fireworks.ai/inference/v1/chat/completions";

#[derive(Clone)]
pub struct FireworksClient {
    http: Client,
    api_key: String,
    model: String,
}

#[derive(Serialize)]
struct ChatRequest {
    model: String,
    messages: Vec<ChatMessage>,
    temperature: f32,
    max_tokens: u32,
}

#[derive(Serialize, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: ResponseMessage,
}

#[derive(Deserialize)]
struct ResponseMessage {
    content: Option<String>,
    #[allow(dead_code)]
    reasoning_content: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AgentDecision {
    pub recipient: String,
    pub message: String,
    pub log_note: String,
}

impl FireworksClient {
    pub fn new(api_key: String, model: String) -> Result<Self> {
        let http = Client::builder()
            .timeout(Duration::from_secs(90))
            .build()
            .context("failed to build HTTP client")?;
        Ok(Self {
            http,
            api_key,
            model,
        })
    }

    pub async fn complete_agent_turn(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<AgentDecision> {
        let request = ChatRequest {
            model: self.model.clone(),
            messages: vec![
                ChatMessage {
                    role: "system".to_string(),
                    content: system_prompt.to_string(),
                },
                ChatMessage {
                    role: "user".to_string(),
                    content: user_prompt.to_string(),
                },
            ],
            temperature: 0.75,
            max_tokens: 1536,
        };

        let resp = self
            .http
            .post(FIREWORKS_CHAT_URL)
            .bearer_auth(&self.api_key)
            .json(&request)
            .send()
            .await
            .context("failed to send request to Fireworks API")?;

        let status = resp.status();
        let body = resp
            .text()
            .await
            .context("failed to read Fireworks API response body")?;

        if !status.is_success() {
            return Err(anyhow!("Fireworks API error ({}): {}", status, body));
        }

        let parsed: ChatResponse = serde_json::from_str(&body)
            .with_context(|| format!("failed to parse Fireworks API JSON: {}", body))?;

        let raw_content = parsed
            .choices
            .into_iter()
            .next()
            .and_then(|c| c.message.content)
            .unwrap_or_default();

        Ok(parse_agent_decision(&raw_content))
    }
}

/// Strips optional `<think>...</think>` blocks and extracts the structured JSON decision.
/// Falls back gracefully to a broadcast message if the model did not return valid JSON.
pub fn parse_agent_decision(raw: &str) -> AgentDecision {
    let cleaned = strip_think_tags(raw);
    let trimmed = cleaned.trim();

    if let Some(json_str) = extract_json_object(trimmed) {
        if let Ok(mut decision) = serde_json::from_str::<AgentDecision>(json_str) {
            decision.recipient = decision.recipient.trim().to_string();
            decision.message = normalize_whitespace(&decision.message);
            decision.log_note = normalize_whitespace(&decision.log_note);
            if !decision.message.is_empty() {
                if decision.log_note.is_empty() {
                    decision.log_note = truncate_words(&decision.message, 12);
                }
                return decision;
            }
        }
    }

    let fallback_msg = normalize_whitespace(trimmed);
    let message = if fallback_msg.is_empty() {
        "(nods thoughtfully and listens)".to_string()
    } else {
        fallback_msg
    };
    let log_note = truncate_words(&message, 12);

    AgentDecision {
        recipient: "ALL".to_string(),
        message,
        log_note,
    }
}

fn strip_think_tags(input: &str) -> String {
    let mut s = input.to_string();
    while let Some(start) = s.find("<think>") {
        if let Some(end_rel) = s[start..].find("</think>") {
            let end = start + end_rel + "</think>".len();
            s.replace_range(start..end, "");
        } else {
            s.truncate(start);
            break;
        }
    }
    s
}

fn extract_json_object(input: &str) -> Option<&str> {
    let start = input.find('{')?;
    let end = input.rfind('}')?;
    if end > start {
        Some(&input[start..=end])
    } else {
        None
    }
}

fn normalize_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_words(s: &str, max_words: usize) -> String {
    let words: Vec<&str> = s.split_whitespace().collect();
    if words.len() <= max_words {
        words.join(" ")
    } else {
        format!("{}...", words[..max_words].join(" "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_clean_json() {
        let raw = r#"{"recipient":"Devon","message":"Want to team up on the budget?","log_note":"Proposed budget alliance to Devon"}"#;
        let dec = parse_agent_decision(raw);
        assert_eq!(dec.recipient, "Devon");
        assert_eq!(dec.message, "Want to team up on the budget?");
        assert_eq!(dec.log_note, "Proposed budget alliance to Devon");
    }

    #[test]
    fn strips_think_and_fences() {
        let raw = "<think>internal thoughts</think>\n```json\n{\"recipient\": \"ALL\", \"message\": \"Let's compare options.\", \"log_note\": \"Asked group to compare options\"}\n```";
        let dec = parse_agent_decision(raw);
        assert_eq!(dec.recipient, "ALL");
        assert_eq!(dec.message, "Let's compare options.");
        assert_eq!(dec.log_note, "Asked group to compare options");
    }

    #[test]
    fn falls_back_on_plain_text() {
        let raw = "I think we should take a vote soon.";
        let dec = parse_agent_decision(raw);
        assert_eq!(dec.recipient, "ALL");
        assert_eq!(dec.message, "I think we should take a vote soon.");
        assert!(!dec.log_note.is_empty());
    }
}
