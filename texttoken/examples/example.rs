use texttoken::{tokenize, tokenize_keep_uri, words_from_string, TokenizerBuilder};

fn main() {
    // === Basic tokenization ===
    println!("=== Basic tokenization ===");
    let text = "The cat sat on the mat. It was a sunny day!";
    let tokens = tokenize(text);
    println!("Input:  \"{text}\"");
    println!("Tokens: {tokens:?}\n");

    // === Punctuation handling ===
    println!("=== Punctuation handling ===");
    let text = "Hello, world! How are you? I'm fine (thanks).";
    let tokens = tokenize(text);
    println!("Input:  \"{text}\"");
    println!("Tokens: {tokens:?}\n");

    // === Unicode support ===
    println!("=== Unicode support ===");
    let text = "café résumé naïve";
    let tokens = tokenize(text);
    println!("Input:  \"{text}\"");
    println!("Tokens: {tokens:?}\n");

    // === URI-preserving tokenization ===
    println!("=== URI-preserving tokenization ===");
    let text = "Visit https://example.com/path?q=rust today.";
    let tokens = tokenize_keep_uri(text);
    println!("Input:  \"{text}\"");
    println!("Tokens: {tokens:?}\n");

    // === words_from_string ===
    println!("=== words_from_string ===");
    let text = "President Bush went to China.";
    let words = words_from_string(text);
    println!("Input: \"{text}\"");
    println!("Words: {words:?}\n");

    // === Custom builder ===
    println!("=== Custom TokenizerBuilder ===");
    let tokens = TokenizerBuilder::new()
        .delimiters(&[' ', '|', ','])
        .discard(&[' ', ','])
        .tokenize("one|two,three four");
    println!("Input:  \"one|two,three four\"");
    println!("Tokens: {tokens:?}");

    println!("\nAll examples completed successfully!");
}
