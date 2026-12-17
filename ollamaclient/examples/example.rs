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
