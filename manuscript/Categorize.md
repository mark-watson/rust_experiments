# NLP: Text Categorization and Summarization

A news aggregator that dumps every article into a single feed is not useful. One that organizes articles by topic — politics, economics, science, sports — is. A search engine that returns ten-page documents is not useful. One that surfaces the three most relevant sentences is. **Text categorization** and **extractive summarization** are the tools that make large document collections navigable.

Both tasks have long histories in information retrieval and AI. Text categorization dates to the 1960s, when researchers explored automatic document indexing for library systems. Extractive summarization — selecting the most important existing sentences from a document rather than generating new ones — was studied systematically in the 1950s by Hans Peter Luhn at IBM, who showed that sentences containing frequent important words made reliable summaries. The system in this chapter is a direct descendant of Luhn's word-frequency approach.

Modern transformer-based systems learn rich semantic representations from billions of documents and achieve impressive categorization accuracy on benchmarks. But heuristic systems based on keyword weights remain competitive for many production applications. They are fast (microseconds per document, not milliseconds), transparent (you can inspect why a document was labeled economics), predictable (adding a keyword has a deterministic effect), and require no training data. For real-time filtering of a high-volume news feed or a focused topic tracker, these advantages often outweigh the accuracy difference.

This chapter implements both tasks. The project is ported from the Common Lisp `categorize_summarize` library.

The source code for this chapter is in the **categorize** crate.


## Crate Dependencies

The **categorize** crate has no external dependencies:

```toml
[package]
name = "categorize"
version = "0.1.0"
edition = "2021"
```


## Topic Models and Scoring Structs

We model topics as weighted keyword tables. Each `Category` holds a topic name and a `HashMap` mapping keywords to numeric weights. The weights reflect the relative informativeness of each keyword for the topic — a word strongly associated with economics (like "debt" or "GDP") has a higher weight than a general word (like "said" or "made"):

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

These three structs form a clean pipeline type: categories go in, `CategoryScore` results come out of categorization, and `SentenceScore` results come out of summarization. Each struct derives `Clone` so callers can freely copy results without worrying about lifetime entanglement.

The built-in categories (economy, health, politics, technology, sports, science) are defined in `default_categories()`, with keyword weights derived from corpus frequency analysis:

```rust
pub fn default_categories() -> Vec<Category> {
    vec![
        Category {
            name: "economy".into(),
            keywords: HashMap::from([
                ("debt".into(), 3826.0),
                ("money".into(), 1809.0),
                ("business".into(), 1631.0),
                // ... many more
            ]),
        },
        // ...
    ]
}
```

The numeric weights look arbitrary but they encode a meaningful signal: a word with weight 3826 contributes roughly twice as much to the category score as one with weight 1900. Documents about the same topic tend to use the same high-weight words repeatedly, which concentrates their total score on one category and pushes other categories far below the scoring threshold.


## Categorization Algorithm

To categorize a document, we sum the weights of all matching keywords for each category, then rank categories by score and filter out weak matches:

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

The inner iterator chain is worth tracing carefully:

1. `words.iter()` yields shared references to each word string.
2. `.map(|w| w.to_lowercase())` converts each word to lowercase for case-insensitive matching, producing owned `String` values.
3. `.filter_map(|lw| cat.keywords.get(&lw))` looks up each lowercased word in the category's keyword map. If the word is not present, `get` returns `None` and `filter_map` drops it. If it is present, `get` returns `Some(&f64)` and `filter_map` unwraps it.
4. `.sum()` adds all the `&f64` values, type-inferring the result as `f64`.

This chain computes the category score for one category in a single expression with no temporary allocations beyond the lowercase strings.

### Rust Concept: Sorting Floats with `total_cmp`

Rust's `f64` does not implement `Ord` — the standard total ordering trait required by `sort_by`. The reason is that floating-point arithmetic defines `NaN` (Not a Number), and `NaN` has no meaningful ordering relationship to any other value: `NaN < 1.0`, `NaN > 1.0`, and `NaN == NaN` are all `false`. A total ordering cannot be defined for a type with values that are not comparable to anything.

The `f64::total_cmp` method implements the IEEE 754 total ordering, which places `NaN` at defined positions relative to other values. For AI applications where keyword weights are always finite numbers, `total_cmp` is the correct and safe choice:

```rust
scores.sort_by(|a, b| b.score.total_cmp(&a.score));
```

Note `b.total_cmp(a)` (reversed) to sort descending — highest scores first.

`Vec::retain(predicate)` filters the vector in-place, keeping only elements for which the predicate returns `true`. Unlike collecting into a new `Vec`, `retain` does not allocate — it shifts elements down within the existing allocation. The threshold `top.score / 2.0` ensures we keep categories within a factor of two of the best match, filtering out topics that appeared incidentally (a single passing mention) but did not dominate the document.


## Extractive Summarization Algorithm

Extractive summarization selects existing sentences from the document rather than generating new ones — a critical distinction from modern abstractive summarizers like GPT-4, which paraphrase and synthesize. Extractive summaries are guaranteed to contain only verbatim text from the source, which is important for legal, medical, and journalistic applications where attribution and accuracy matter.

Our algorithm follows Luhn's original 1958 insight: sentences that contain many high-weight topic keywords are likely to be important sentences. We measure keyword *density* (score per word) rather than raw keyword count to avoid favoring long sentences simply for their length:

```rust
pub fn summarize(words: &[String], categories: &[CategoryScore], all_categories: &[Category]) -> String {
    // Build a combined keyword weight map from the matched categories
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

    // Walk the token stream, scoring and segmenting into sentences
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
            // Restrict to sentences of reasonable length (avoid fragments and run-ons)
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

    // Return the top three sentences by density score
    sentences.sort_by(|a, b| b.score.total_cmp(&a.score));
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

Several design choices here are worth noting:

The weight map multiplies keyword weights by `cs.score * 0.01` — scaling the weights by the category score means that words from more strongly matched categories contribute more to sentence scoring. A document that scores 5000 for "economy" and 200 for "technology" will have its economic keywords weighted 25x more heavily in sentence selection.

The sentence length filter (`len > 4 && len < 30`) excludes very short fragments that are unlikely to convey complete ideas, and very long run-on sentences that tend to score well simply by containing many words. The threshold `sentence_score > 0.4` prevents low-density sentences from appearing in the summary even if nothing better is available.

The final three lines select the top sentences from the sorted list:

```rust
sentences[..max]
    .iter()
    .map(|s| s.text.as_str())
    .collect::<Vec<_>>()
    .join(" ")
```

`sentences[..max]` takes a slice of the first `max` elements. `.map(|s| s.text.as_str())` borrows each text as a `&str`. `.collect::<Vec<_>>()` gathers the references, and `.join(" ")` produces the final summary string. The type annotation `<Vec<_>>` on `collect` is required here because the compiler cannot infer the exact collection type from context.


## Running the Example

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

The sentence "The weather is nice today" is correctly omitted — it contains no economy keywords and has a near-zero density score. The three retained sentences are all topically central, and they would make a serviceable abstract for the article.


## Wrap-up

You have now completed the full NLP pipeline: raw text → tokens → POS tags → entities → category scores → summary sentences. Five crates working in sequence, each building on the previous one, all written in pure safe Rust with no external dependencies and no runtime file I/O.

This architecture is not just a teaching exercise. The same keyword-weight categorization approach powers production document triage systems that process millions of documents per day. The same extractive summarization logic appears in search result snippets, email digest generators, and legal document reviewers. The ability to inspect and modify the keyword tables gives operators fine-grained control that neural systems simply cannot match.

What comes next is a different kind of AI: algorithms that search and optimize rather than classify. In the following chapters we will implement genetic algorithms, neural networks, and graph search — the classical toolkit that powered AI before the deep learning revolution, and that still solves problems that neural models handle poorly: combinatorial optimization, structured search, and formal reasoning. The same Rust patterns — closures for fitness functions, `Vec<Vec<f64>>` for weight matrices, trait objects for algorithm polymorphism — await us there.
