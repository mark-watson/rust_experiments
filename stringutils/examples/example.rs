use stringutils::{
    contains_any, file_to_string, node_name_from_uri, replace_all, trim_punctuation,
};

fn main() {
    // === replace_all ===
    println!("=== replace_all ===");
    let result = replace_all("hello world, hello Rust", "hello", "greetings");
    println!("replace_all: {result}");

    // === node_name_from_uri ===
    println!("\n=== node_name_from_uri ===");
    let uris = [
        "https://en.wikipedia.org/wiki/Rust_(programming_language)",
        "http://example.com/path?key=value",
        "https://dbpedia.org/resource/Berlin",
    ];
    for uri in &uris {
        let name = node_name_from_uri(uri);
        println!("{uri}\n  → {name}");
    }

    // === contains_any ===
    println!("\n=== contains_any ===");
    let text = "The quick brown fox jumps over the lazy dog";
    println!("Text: \"{text}\"");
    println!(
        "  contains [\"cat\", \"fox\"]: {}",
        contains_any(text, &["cat", "fox"])
    );
    println!(
        "  contains [\"cat\", \"bird\"]: {}",
        contains_any(text, &["cat", "bird"])
    );

    // === trim_punctuation ===
    println!("\n=== trim_punctuation ===");
    let samples = ["...hello...", "(test)", "no-change", "<<quoted>>", "123!"];
    for s in &samples {
        println!("  \"{s}\" → \"{}\"", trim_punctuation(s));
    }

    // === file_to_string ===
    println!("\n=== file_to_string ===");
    let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
    match file_to_string(manifest) {
        Ok(content) => {
            let first_line = content.lines().next().unwrap_or("");
            println!("First line of Cargo.toml: {first_line}");
        }
        Err(e) => println!("Error reading file: {e}"),
    }

    println!("\nAll examples completed successfully!");
}
