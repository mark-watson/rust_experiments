use fasttag::{tag, tag_string};

fn main() {
    // === Basic POS tagging ===
    println!("=== Basic POS tagging ===");
    let words = vec!["the", "cat", "ran", "quickly"];
    let tags = tag(&words);
    println!("Words: {words:?}");
    println!("Tags:  {tags:?}\n");

    // === tag_string convenience function ===
    println!("=== tag_string ===");
    let sentences = [
        "President Bush went to China",
        "The stock market crashed yesterday",
        "She is running very quickly",
        "The beautiful painting was created by Monet",
    ];

    for sentence in &sentences {
        let pairs = tag_string(sentence);
        let tagged: Vec<String> = pairs.iter().map(|(w, t)| format!("{w}/{t}")).collect();
        println!("{}", tagged.join(" "));
    }

    // === Demonstrating transformation rules ===
    println!("\n=== Transformation rules ===");

    // Rule 4: words ending in "ly" → RB (adverb)
    let tags = tag(&["quickly"]);
    println!("\"quickly\" → {} (Rule: -ly → RB)", tags[0]);

    // Rule 7: singular noun ending in "s" → NNS (plural)
    let tags = tag(&["cats"]);
    println!("\"cats\"    → {} (Rule: -s → NNS)", tags[0]);

    // Rule 8: noun ending in "ing" → VBG (gerund)
    let tags = tag(&["running"]);
    println!("\"running\" → {} (Rule: -ing → VBG)", tags[0]);

    // Rule 2: number detection
    let tags = tag(&["3.14"]);
    println!("\"3.14\"    → {} (Rule: number → CD)", tags[0]);

    println!("\nAll examples completed successfully!");
}
