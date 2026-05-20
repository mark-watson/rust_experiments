use categorize::{categorize, default_categories, summarize};

fn to_words(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

fn main() {
    let cats = default_categories();

    // === Categorization ===
    println!("=== Categorization ===\n");

    let texts = [
        "The stock market crashed and the economy is in recession with rising debt",
        "The new software algorithm uses machine learning and artificial intelligence",
        "The patients received treatment at the hospital for the disease",
        "The president and congress debated the election reform bill",
        "The team won the championship game in the football league",
        "The research study discovered a new quantum physics theory",
    ];

    for text in &texts {
        let words = to_words(text);
        let scores = categorize(&words, &cats);
        let top_categories: Vec<String> = scores
            .iter()
            .map(|s| format!("{} ({:.0})", s.name, s.score))
            .collect();
        println!("Text: \"{text}\"");
        println!("  → {}\n", top_categories.join(", "));
    }

    // === Summarization ===
    println!("=== Summarization ===\n");

    let article = "The economy is struggling . \
                   Unemployment is rising and the stock market is falling . \
                   Interest rate changes affect the market . \
                   The weather is nice today . \
                   Government spending on the budget continues to increase . \
                   Consumer prices and inflation are rising steadily .";

    let words = to_words(article);
    let scores = categorize(&words, &cats);
    let summary = summarize(&words, &scores, &cats);

    println!("Article: \"{article}\"\n");
    println!("Categories:");
    for s in &scores {
        println!("  {} ({:.0})", s.name, s.score);
    }
    println!("\nSummary: {summary}");

    println!("\nAll examples completed successfully!");
}
