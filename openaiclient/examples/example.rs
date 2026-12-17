// examples/example.rs
//
// Demonstrates simple completion and tool use (function calling) with OpenAI.
// Run with:
//   OPENAI_API_KEY=sk-... cargo run -p openaiclient --example openaiclient-example

use openaiclient::{Message, OpenAiClient, Tool, ToolFunction};
use serde_json::json;
use std::error::Error;

// `Box<dyn Error>` can hold any error type, so `?` works on OpenAiError,
// serde_json::Error, and others in the same function.
type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn simple_completion(client: &OpenAiClient) -> Result<()> {
    println!("=== Simple Completion ===\n");
    let response = client.completions("Briefly explain what a transformer model is in AI.")?;
    println!("{response}\n");
    Ok(())
}

/// Our "tool": in a real program this would call a weather API.
fn get_weather(city: &str, units: &str) -> serde_json::Value {
    json!({
        "city": city,
        "temperature": if units == "fahrenheit" { 72 } else { 22 },
        "conditions": "partly cloudy",
        "humidity": "65%"
    })
}

fn tool_use_example(client: &OpenAiClient) -> Result<()> {
    println!("=== Tool Use (Function Calling) ===\n");

    let tools = vec![Tool {
        tool_type: "function".into(),
        function: ToolFunction {
            name: "get_weather".into(),
            description: "Get current weather conditions for a city.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name"
                    },
                    "units": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature units"
                    }
                },
                "required": ["city"]
            }),
        },
    }];

    // Step 1: Send the prompt along with the list of tools.
    let mut messages = vec![Message::user(
        "What's the weather in Paris? Also check London in fahrenheit.",
    )];
    let response = client.post_chat(&messages, Some(&tools))?;
    let assistant_msg = response
        .choices
        .first()
        .and_then(|choice| choice.message.clone())
        .ok_or("response contained no message")?;

    let Some(tool_calls) = assistant_msg.tool_calls.clone() else {
        // The model answered directly without calling a tool.
        println!("{}", assistant_msg.content.unwrap_or_default());
        return Ok(());
    };

    // Step 2: Run each requested tool call and record the results.
    // The assistant message (with its tool_calls) must stay in the history.
    messages.push(assistant_msg);
    for call in &tool_calls {
        println!(
            "Tool call: {}({})",
            call.function.name, call.function.arguments
        );
        let args: serde_json::Value = serde_json::from_str(&call.function.arguments)?;
        let city = args["city"].as_str().ok_or("tool call is missing `city`")?;
        let units = args["units"].as_str().unwrap_or("celsius");
        let weather = get_weather(city, units);
        println!("  → {weather}\n");
        messages.push(Message::tool(&call.id, &weather.to_string()));
    }

    // Step 3: Send the tool results back so the model can write its answer.
    let follow_up = client.chat(&messages, None)?;
    println!("{follow_up}");
    Ok(())
}

fn main() -> Result<()> {
    if std::env::var("OPENAI_API_KEY").is_err() {
        eprintln!("Set OPENAI_API_KEY environment variable to run this example.");
        eprintln!("Example: OPENAI_API_KEY=sk-... cargo run -p openaiclient --example openaiclient-example");
        std::process::exit(1);
    }

    let client = OpenAiClient::new();
    simple_completion(&client)?;
    tool_use_example(&client)?;
    Ok(())
}
