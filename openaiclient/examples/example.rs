// examples/example.rs
//
// Demonstrates simple completion and tool use (function calling) with OpenAI.
// Run with:
//   OPENAI_API_KEY=sk-... cargo run -p openaiclient --example example

use openaiclient::{Message, OpenAiClient, Tool, ToolFunction};
use serde_json::json;

fn simple_completion() {
    println!("=== Simple Completion ===\n");

    let client = OpenAiClient::new();
    let response = client
        .completions("Briefly explain what a transformer model is in AI.")
        .unwrap();

    println!("{response}\n");
}

fn tool_use_example() {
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

    let client = OpenAiClient::new();

    // Step 1: Send the prompt with tools
    let mut messages: Vec<Message> = vec![Message::user(
        "What's the weather in Paris? Also check London in fahrenheit.",
    )];

    let response = client.post_chat(&messages, Some(&tools)).unwrap();
    let choice = response.choices.first().unwrap();
    let assistant_msg = choice.message.as_ref().unwrap();

    if let Some(tool_calls) = &assistant_msg.tool_calls {
        // Keep the assistant message (with tool_calls) for context
        messages.push(assistant_msg.clone());

        for call in tool_calls {
            let args: serde_json::Value =
                serde_json::from_str(&call.function.arguments).unwrap();
            println!(
                "Tool call: {}({})",
                call.function.name,
                call.function.arguments
            );

            // Stubbed weather data
            let city = args["city"].as_str().unwrap();
            let units = args["units"].as_str().unwrap_or("celsius");
            let weather = json!({
                "city": city,
                "temperature": if units == "fahrenheit" { 72 } else { 22 },
                "conditions": "partly cloudy",
                "humidity": "65%"
            });
            println!("  → {weather}\n");

            messages.push(Message::tool(
                &call.id,
                &serde_json::to_string(&weather).unwrap(),
            ));
        }

        // Step 2: Follow-up with tool results
        let follow_up = client.chat(&messages, None).unwrap();
        println!("{follow_up}");
    } else if let Some(content) = &assistant_msg.content {
        println!("{content}");
    }
}

fn main() {
    if std::env::var("OPENAI_API_KEY").is_err() {
        eprintln!("Set OPENAI_API_KEY environment variable to run this example.");
        eprintln!("Example: OPENAI_API_KEY=sk-... cargo run -p openaiclient --example example");
        std::process::exit(1);
    }

    simple_completion();
    tool_use_example();
}
