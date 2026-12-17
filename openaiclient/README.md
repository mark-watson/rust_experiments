# openaiclient

An OpenAI API client for chat completions and tool use (function calling).

Run the example:

```
cargo run --example openaiclient-example
```
 
## Rust Concepts Covered

| Concept | Where |
|---------|-------|
| `std::env::var()` | Reading `OPENAI_API_KEY`, `OPENAI_MODEL` env vars |
| `reqwest` POST | Sending JSON body with Bearer auth to OpenAI API |
| `serde` derive | `Message`, `Tool`, `ToolCall`, `ChatResponse` structs |
| `serde_json::Value` | Flexible JSON Schema for tool parameters |
| Custom error enum | `OpenAiError` with Http, Json, Api variants |
| `From` trait | Error conversion for `?` operator |
| `Default` trait | `OpenAiClient::default()` constructor |
| Builder methods | `with_model()` |

## API

| Function | Description |
|----------|-------------|
| `OpenAiClient::new()` | Create client (reads env vars) |
| `OpenAiClient::with_model(model)` | Create with specific model |
| `client.completions(prompt)` | Chat completion → `String` |
| `client.completions_with_tools(prompt, tools)` | Completion with tools → `ChatResponse` |
| `client.chat(messages, tools)` | Multi-message chat → `String` |
| `client.post_chat(messages, tools)` | Low-level chat → `ChatResponse` |

## Message helpers

```rust,no_run
use openaiclient::Message;

Message::user("Hello");
Message::assistant("Hi there!");
Message::tool("call_abc123", r#"{"temp": 22}"#);
```

## Tool definition

```rust,no_run
use openaiclient::{Tool, ToolFunction};
use serde_json::json;

let tools = vec![Tool {
    tool_type: "function".into(),
    function: ToolFunction {
        name: "get_weather".into(),
        description: "Get current weather for a city.".into(),
        parameters: json!({
            "type": "object",
            "properties": {
                "city": { "type": "string", "description": "City name" },
                "units": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"]
                }
            },
            "required": ["city"]
        }),
    },
}];
```

## Configuration

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `OPENAI_API_KEY` | — | OpenAI API key (required) |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model to use |
| `OPENAI_BASE_URL` | `https://api.openai.com` | API base URL |

## Build & Test

```bash
# Unit tests (offline)
cargo test -p openaiclient

# Integration tests (requires OPENAI_API_KEY)
cargo test -p openaiclient -- --ignored
```

## Example

```rust,no_run
use openaiclient::OpenAiClient;

let client = OpenAiClient::new();
let response = client.completions("Briefly explain what a transformer model is in AI.").unwrap();
println!("{response}");
```

Run the full example (requires `OPENAI_API_KEY`):

```bash
OPENAI_API_KEY=sk-... cargo run -p openaiclient --example openaiclient-example
```

Set a custom model:

```bash
OPENAI_API_KEY=sk-... OPENAI_MODEL=gpt-4o cargo run -p openaiclient --example openaiclient-example
```

## License

Copyright Mark Watson. Apache 2 License.
