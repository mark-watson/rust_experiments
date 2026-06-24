use ollamaclient::OllamaClient;
use std::env;

fn main() {
    let model = env::var("OLLAMA_MODEL").unwrap_or_else(|_| "qwen3.5:2b".into());
    let client = OllamaClient::with_model(&model);
    println!("Using model: {model}\n");

    println!("=== With system prompt ===");
    match client.completions_with_system(
        "You are a helpful assistant twho provides concise quick answers.",
        "What is Rust?",
    ) {
        Ok(response) => println!("{response}\n"),
        Err(e) => eprintln!("Error: {e}\n"),
    }

    println!("=== Basic completion ===");
    match client.completions("What is the capital of France?") {
        Ok(response) => println!("{response}\n"),
        Err(e) => eprintln!("Error: {e}\n"),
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
        Err(e) => eprintln!("Error: {e}\n"),
    }

    println!("=== Answer question ===");
    match client.answer_question("What is 2+2?") {
        Ok(response) => println!("{response}\n"),
        Err(e) => eprintln!("Error: {e}\n"),
    }

    println!("All examples completed successfully!");
}
