use ollamaclient::OllamaClient;
use std::env;

fn main() {
    let model = env::var("OLLAMA_MODEL").unwrap_or_else(|_| "qwen3:1.7b".into());
    let client = OllamaClient::with_model(&model);

    let response = client
        .completions("What is the capital of France?")
        .unwrap();
    println!("=== Basic completion ===");
    println!("{response}\n");

    let response = client
        .completions_with_system(
            "You are a helpful assistant that speaks like a pirate.",
            "What is Rust?",
        )
        .unwrap();
    println!("=== With system prompt ===");
    println!("{response}\n");

    let response = client
        .summarize(
            "Rust is a multi-paradigm, general-purpose programming language that \
             emphasizes performance, type safety, and concurrency. It enforces memory \
             safety — meaning that all references point to valid memory — without \
             requiring a garbage collector. Rust's type system is designed to be safe \
             and its ownership model guarantees memory safety and thread safety.",
        )
        .unwrap();
    println!("=== Summarize ===");
    println!("{response}\n");

    let response = client.answer_question("What is 2+2?").unwrap();
    println!("=== Answer question ===");
    println!("{response}\n");

    println!("All examples completed successfully!");
}
