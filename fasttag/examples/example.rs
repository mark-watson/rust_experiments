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
    // These words are NOT in the lexicon, so each starts out as the default
    // "NN" and one of the suffix rules corrects it.
    println!("\n=== Transformation rules (words not in the lexicon) ===");
    let examples = [
        ("photobombed", "Rule 3: -ed → VBN"),
        ("glitchily", "Rule 4: -ly → RB"),
        ("geospatial", "Rule 5: -al → JJ"),
        ("chatbots", "Rule 7: -s → NNS"),
        ("vlogging", "Rule 8: -ing → VBG"),
        ("3.14", "Rule 2: number → CD"),
    ];
    for (word, rule) in examples {
        let tags = tag(&[word]);
        println!("{word:<12} → {:<4} ({rule})", tags[0]);
    }

    println!("\nAll examples completed successfully!");
}
