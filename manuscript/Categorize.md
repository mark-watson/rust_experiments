# NLP: Text Categorization and Summarization

Analyzing large bodies of text requires tools to determine what topics the text covers (categorization) and to condense the information into a brief digest (extractive summarization). While deep learning models can perform these tasks, simple heuristic algorithms are fast, deterministic, and serve as excellent baselines.

In this chapter, we build a text categorization and extractive summarization library. This project is ported from the Common Lisp `categorize_summarize` library. It uses pre-weighted keyword tables to score text against topics, and scores individual sentences based on the density of topic keywords to generate summaries.

The source code for this chapter is in the **categorize** crate.


## Crate Dependencies

The **categorize** crate has no external dependencies. It is written using the Rust standard library:

```toml
[package]
name = "categorize"
version = "0.1.0"
edition = "2021"
```


## Topic Models and Scoring Structs

We define topic categories using a `Category` struct, which contains a topic name and a map of keywords to numeric weights:

```rust
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct Category {
    pub name: String,
    pub keywords: HashMap<String, f64>,
}

#[derive(Debug, Clone)]
pub struct CategoryScore {
    pub name: String,
    pub score: f64,
}

#[derive(Debug, Clone)]
pub struct SentenceScore {
    pub text: String,
    pub score: f64,
}
```

The built-in categories (economy, health, politics, technology, sports, science) are defined in `default_categories()`, storing terms and their associated weights:

```rust
pub fn default_categories() -> Vec<Category> {
    vec![
        Category {
            name: "economy".into(),
            keywords: HashMap::from([
                ("debt".into(), 3826.0),
                ("money".into(), 1809.0),
                ("business".into(), 1631.0),
                // ...
            ]),
        },
        // ...
    ]
}
```


## Categorization Algorithm

To categorize text, we sum the weights of all matching keywords for each category. We then sort the categories by score in descending order, and filter out categories that fall below a threshold (half of the top-performing category score):

```rust
pub fn categorize(words: &[String], categories: &[Category]) -> Vec<CategoryScore> {
    let mut scores: Vec<CategoryScore> = categories
        .iter()
        .filter_map(|cat| {
            let total: f64 = words
                .iter()
                .map(|w| w.to_lowercase())
                .filter_map(|lw| cat.keywords.get(&lw))
                .sum();

            if total > 0.01 {
                Some(CategoryScore {
                    name: cat.name.clone(),
                    score: (total * 10.0).round() / 10.0,
                })
            } else {
                None
            }
        })
        .collect();

    // Sort descending by score
    scores.sort_by(|a, b| b.score.total_cmp(&a.score));

    // Filter: keep only scores above half the top score
    if let Some(top) = scores.first() {
        let cutoff = top.score / 2.0;
        scores.retain(|s| s.score >= cutoff);
    }

    scores
}
```

### Rust Concept: Sorting floats with `total_cmp`

In Rust, float types (`f32` and `f64`) do not implement the `Ord` trait because they can represent `NaN` (Not a Number), which does not have a total ordering. Consequently, you cannot use a simple `a.cmp(b)` comparison when sorting floats.

Instead, we use `f64::total_cmp`, which implements a total ordering for floating-point numbers:

```rust
scores.sort_by(|a, b| b.score.total_cmp(&a.score));
```

This ensures the compiler can sort our category results safely and deterministically without panicking on unexpected float values. We also use `Vec::retain` to filter the sorted list in-place, keeping only elements above the score threshold.


## Extractive Summarization Algorithm

Extractive summarization works by selecting a subset of existing sentences from the original text that represent the most important information. We implement a density-based scoring approach:
1. Build a combined keyword weight table from the matched categories.
2. Segment the text into sentences by looking for punctuation marks (`.`, `!`, `;`).
3. Score each sentence by summing the keyword weights of its words, and divide by the length of the sentence to calculate word-density (preventing long sentences from having an unfair advantage).
4. Sort the sentences by density score, and return the top three sentences joined as a summary.

```rust
pub fn summarize(words: &[String], categories: &[CategoryScore], all_categories: &[Category]) -> String {
    // Build combined keyword weight map from matched categories
    let mut weight_map: HashMap<String, f64> = HashMap::new();
    for cs in categories {
        for cat in all_categories {
            if cat.name == cs.name {
                for (word, weight) in &cat.keywords {
                    *weight_map.entry(word.clone()).or_default() += weight * cs.score * 0.01;
                }
            }
        }
    }

    // Split words into sentences and score each
    let mut sentences: Vec<SentenceScore> = Vec::new();
    let mut current_sentence: Vec<String> = Vec::new();
    let mut score: f64 = 0.0;

    for w in words {
        let lw = w.to_lowercase();
        if let Some(&weight) = weight_map.get(&lw) {
            score += weight;
        }
        current_sentence.push(w.clone());

        if w == "." || w == "!" || w == ";" {
            let len = current_sentence.len();
            // Restrict summary sentences to reasonable lengths
            if len > 4 && len < 30 {
                let sentence_score = score / (1 + len) as f64;
                if sentence_score > 0.4 {
                    let mut text = current_sentence.join(" ");
                    text = text.replace(" .", ".");
                    text = text.replace(" !", "!");
                    text = text.replace(" ;", ";");
                    sentences.push(SentenceScore {
                        text,
                        score: sentence_score,
                    });
                }
            }
            current_sentence.clear();
            score = 0.0;
        }
    }

    // Sort by score descending
    sentences.sort_by(|a, b| b.score.total_cmp(&a.score));

    // Take top sentences (up to 3)
    let max = sentences.len().min(3);
    if max == 0 {
        return "<no summary>".to_string();
    }

    sentences[..max]
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}
```


## Running the Example

The example program (`examples/example.rs`) demonstrates both categorization and summarization:

```rust
use categorize::{categorize, default_categories, summarize};

fn to_words(s: &str) -> Vec<String> {
    s.split_whitespace().map(String::from).collect()
}

fn main() {
    let cats = default_categories();

    // === Categorization ===
    println!("=== Categorization ===\n");
    let text = "The stock market crashed and the economy is in recession with rising debt";
    let words = to_words(text);
    let scores = categorize(&words, &cats);
    let top_categories: Vec<String> = scores
        .iter()
        .map(|s| format!("{} ({:.0})", s.name, s.score))
        .collect();
    println!("Text: \"{text}\"\n  → {}\n", top_categories.join(", "));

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
    println!("Summary: {summary}");
}
```

Run it using Cargo:

```bash
$ cargo run --example example -p categorize
=== Categorization ===

Text: "The stock market crashed and the economy is in recession with rising debt"
  → economy (4863)

=== Summarization ===

Article: "The economy is struggling . Unemployment is rising and the stock market is falling . Interest rate changes affect the market . The weather is nice today . Government spending on the budget continues to increase . Consumer prices and inflation are rising steadily ."

Summary: Consumer prices and inflation are rising steadily. Unemployment is rising and the stock market is falling. Government spending on the budget continues to increase.
```


## Wrap-up

The **categorize** crate shows:

- Building weighted heuristic classifiers using keyword frequency tables.
- Implementing an extractive summarizer using sentence density scoring.
- Using float-safe sorting algorithms with `f64::total_cmp` and in-place vector filtering with `retain`.

We have completed the natural language processing pipeline. Next, we transition to optimization and search algorithms, starting with genetic algorithms.
