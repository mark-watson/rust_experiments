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

/// A topic category with associated keyword weights.
#[derive(Debug, Clone)]
pub struct Category {
    pub name: String,
    pub keywords: HashMap<String, f64>,
}

/// A category score result.
#[derive(Debug, Clone)]
pub struct CategoryScore {
    pub name: String,
    pub score: f64,
}

/// A scored sentence for summarization.
#[derive(Debug, Clone)]
pub struct SentenceScore {
    /// Position of the sentence in the original document (0 = first).
    pub position: usize,
    pub text: String,
    pub score: f64,
}
```

These three structs form a clean pipeline type: categories go in, `CategoryScore` results come out of categorization, and `SentenceScore` results come out of summarization. `SentenceScore` also records each sentence's `position` in the document, so the summary can list sentences in their original order. Each struct derives `Clone` so callers can freely copy results without worrying about lifetime entanglement.

The built-in categories (economy, health, politics, technology, sports, science) are defined in `default_categories()`, with keyword weights derived from corpus frequency analysis. A small helper function, `category`, keeps the data tables readable: we write plain `&str` literals and the helper converts them to owned `String` keys in one place:

```rust
/// Build a `Category` from a name and a list of `(keyword, weight)` pairs.
///
/// This small helper keeps the data tables below easy to read: we write
/// plain `&str` literals and convert them to owned `String`s in one place.
pub fn category(name: &str, keywords: &[(&str, f64)]) -> Category {
    Category {
        name: name.to_string(),
        keywords: keywords
            .iter()
            .map(|&(word, weight)| (word.to_string(), weight))
            .collect(),
    }
}

pub fn default_categories() -> Vec<Category> {
    vec![
        category(
            "economy",
            &[
                ("debt", 3826.0),
                ("money", 1809.0),
                ("business", 1631.0),
                // ... many more
            ],
        ),
        // ... health, politics, technology, sports, science
    ]
}
```

In `category`, the closure `|&(word, weight)| ...` uses a *pattern* in its parameter: each item is a reference to a tuple, and `&(word, weight)` unpacks it into its two parts in one step. `.collect()` then builds the `HashMap` directly from the `(String, f64)` pairs, because `HashMap` implements `FromIterator` for key/value tuples.

The numeric weights look arbitrary but they encode a meaningful signal: a word with weight 3826 contributes roughly twice as much to the category score as one with weight 1900. Documents about the same topic tend to use the same high-weight words repeatedly, which concentrates their total score on one category and pushes other categories far below the scoring threshold.


## Categorization Algorithm

To categorize a document, we sum the weights of all matching keywords for each category, then rank categories by score and filter out weak matches:

```rust
pub fn categorize(words: &[String], categories: &[Category]) -> Vec<CategoryScore> {
    // Lowercase once up front instead of once per category.
    let lowered: Vec<String> = words.iter().map(|w| w.to_lowercase()).collect();
    let mut scores: Vec<CategoryScore> = categories
        .iter()
        .filter_map(|cat| {
            let total: f64 = lowered.iter().filter_map(|lw| cat.keywords.get(lw)).sum();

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

1. Before looping over categories, we lowercase every word once (`lowered`), so case-insensitive matching doesn't redo that work for each of the six categories.
2. `lowered.iter()` yields shared references to each lowercased word.
3. `.filter_map(|lw| cat.keywords.get(lw))` looks up each word in the category's keyword map. If the word is not present, `get` returns `None` and `filter_map` drops it. If it is present, `get` returns `Some(&f64)` and `filter_map` unwraps it.
4. `.sum()` adds all the `&f64` values; the `let total: f64` annotation tells it what type to produce.

The outer `filter_map` over categories returns `None` for categories with no matching words at all, so they never appear in the results.

### Rust Concept: Sorting Floats with `total_cmp`

Rust's `f64` does not implement `Ord` — the standard total ordering trait required by `sort_by`. The reason is that floating-point arithmetic defines `NaN` (Not a Number), and `NaN` has no meaningful ordering relationship to any other value: `NaN < 1.0`, `NaN > 1.0`, and `NaN == NaN` are all `false`. A total ordering cannot be defined for a type with values that are not comparable to anything.

The `f64::total_cmp` method implements the IEEE 754 total ordering, which places `NaN` at defined positions relative to other values. For AI applications where keyword weights are always finite numbers, `total_cmp` is the correct and safe choice:

```rust
scores.sort_by(|a, b| b.score.total_cmp(&a.score));
```

Note `b.total_cmp(a)` (reversed) to sort descending — highest scores first.

`Vec::retain(predicate)` filters the vector in-place, keeping only elements for which the predicate returns `true`. Unlike collecting into a new `Vec`, `retain` does not allocate — it shifts elements down within the existing allocation. The threshold `top.score / 2.0` keeps categories within a factor of two of the best match. It is a relative cutoff, not a guarantee that a single passing mention will disappear: a high-weight keyword from one mention can still put a second category above the cutoff.


## Extractive Summarization Algorithm

Extractive summarization selects existing sentences from the document rather than generating new ones — a critical distinction from modern abstractive summarizers like GPT-4, which paraphrase and synthesize. Extractive summaries are guaranteed to contain only verbatim text from the source, which is important for legal, medical, and journalistic applications where attribution and accuracy matter.

Summarization needs to know where sentences end, so it expects sentence punctuation as separate tokens. The `words_from_text` helper prepares text that way:

```rust
/// Split text into words, with sentence punctuation (`. ! ? ; ,`) as
/// separate tokens.
///
/// `summarize` needs to see sentence-ending punctuation as its own token, so
/// `"Prices rose."` becomes `["Prices", "rose", "."]`.
///
/// # Examples
///
/// ```
/// let words = categorize::words_from_text("Prices rose, sharply. Why?");
/// assert_eq!(words, vec!["Prices", "rose", ",", "sharply", ".", "Why", "?"]);
/// ```
pub fn words_from_text(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    for raw in text.split_whitespace() {
        // Peel trailing punctuation off the end of the word, e.g. "rose,"
        let word = raw.trim_end_matches(['.', '!', '?', ';', ',']);
        if !word.is_empty() {
            words.push(word.to_string());
        }
        // Each punctuation character we removed becomes its own token.
        for ch in raw[word.len()..].chars() {
            words.push(ch.to_string());
        }
    }
    words
}
```

`trim_end_matches` accepts an array of characters (`['.', '!', '?', ';', ',']`) and strips any of them from the end. Since all of them are one-byte ASCII characters, `raw[word.len()..]` is exactly the punctuation that was removed, and each character becomes its own token.

Our algorithm follows Luhn's original 1958 insight: sentences that contain many high-weight topic keywords are likely to be important sentences. We measure keyword *density* (score per word) rather than raw keyword count to avoid favoring long sentences simply for their length:

```rust
pub fn summarize(
    words: &[String],
    categories: &[CategoryScore],
    all_categories: &[Category],
) -> String {
    // Build combined keyword weight map from matched categories
    let by_name: HashMap<&str, &Category> = all_categories
        .iter()
        .map(|cat| (cat.name.as_str(), cat))
        .collect();
    let mut weight_map: HashMap<String, f64> = HashMap::new();
    for cs in categories {
        if let Some(cat) = by_name.get(cs.name.as_str()) {
            for (word, weight) in &cat.keywords {
                *weight_map.entry(word.clone()).or_default() += weight * cs.score * 0.01;
            }
        }
    }

    // Split words into sentences and score each
    let mut sentences: Vec<SentenceScore> = Vec::new();
    let mut current_sentence: Vec<String> = Vec::new();
    let mut score: f64 = 0.0;
    let mut position = 0;

    for w in words {
        if let Some(&weight) = weight_map.get(&w.to_lowercase()) {
            score += weight;
        }
        current_sentence.push(w.clone());

        let end_of_sentence = matches!(w.as_str(), "." | "!" | "?" | ";");
        if end_of_sentence {
            let len = current_sentence.len();
            // Skip fragments and run-on sentences.
            if len > 4 && len < 30 {
                // Keyword density: score per word, so long sentences
                // don't win just by being long.
                let sentence_score = score / (1 + len) as f64;
                if sentence_score > 0.4 {
                    sentences.push(SentenceScore {
                        position,
                        text: join_words(&current_sentence),
                        score: sentence_score,
                    });
                }
            }
            current_sentence.clear();
            score = 0.0;
            position += 1;
        }
    }

    if sentences.is_empty() {
        return "<no summary>".to_string();
    }

    // Keep the 3 best sentences...
    sentences.sort_by(|a, b| b.score.total_cmp(&a.score));
    sentences.truncate(3);
    // ...but show them in the order they appeared in the document.
    sentences.sort_by_key(|s| s.position);

    sentences
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<&str>>()
        .join(" ")
}

/// Join tokens back into a sentence, attaching punctuation to the
/// previous word: `["Prices", "rose", "."]` → `"Prices rose."`.
fn join_words(words: &[String]) -> String {
    let mut text = String::new();
    for w in words {
        let is_punctuation = matches!(w.as_str(), "." | "!" | "?" | ";" | ",");
        if !text.is_empty() && !is_punctuation {
            text.push(' ');
        }
        text.push_str(w);
    }
    text
}
```

Several design choices here are worth noting:

The weight map multiplies keyword weights by `cs.score * 0.01` — scaling the weights by the category score means that words from more strongly matched categories contribute more to sentence scoring. A document that scores 5000 for "economy" and 3000 for "technology" (both above the 2500 cutoff) gets category weights of 50 and 30 respectively, so its economic keywords count more heavily in sentence selection.

The sentence length filter (`len > 4 && len < 30`) excludes very short fragments that are unlikely to convey complete ideas, and very long run-on sentences that tend to score well simply by containing many words. The threshold `sentence_score > 0.4` prevents low-density sentences from appearing in the summary even if nothing better is available.

Selecting the summary takes three steps on the `sentences` vector:

```rust
sentences.sort_by(|a, b| b.score.total_cmp(&a.score));
sentences.truncate(3);
sentences.sort_by_key(|s| s.position);
```

First we sort by score (best first) and `truncate` the vector to its first three elements, dropping the rest in place. Then we sort the survivors by `position`, so the summary reads in the same order as the original document. Readers expect an extractive summary to preserve the author's flow, and a summary whose sentences jump backwards in time is confusing. `sort_by_key` is a shortcut for `sort_by` when you just compare one field that already has an ordering, like the `usize` position.

Finally, `.map(|s| s.text.as_str())` borrows each sentence text as a `&str`, `.collect::<Vec<&str>>()` gathers them, and `.join(" ")` produces the summary string. The type annotation on `collect` is required because `collect` can build many kinds of collections, and the compiler cannot infer which one we want from `join` alone.

The `join_words` helper turns tokens back into readable text by attaching punctuation to the preceding word, so `["Prices", "rose", "."]` becomes `"Prices rose."` rather than `"Prices rose ."`.


## Running the Example

```rust
use categorize::{categorize, default_categories, summarize, words_from_text};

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
        let words = words_from_text(text);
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

    let article = "The economy is struggling. \
                   Unemployment is rising and the stock market is falling. \
                   Interest rate changes affect the market. \
                   The weather is nice today. \
                   Government spending on the budget continues to increase. \
                   Consumer prices and inflation are rising steadily.";

    let words = words_from_text(article);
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
```

Run it using Cargo:

```bash
$ cargo run --example categorize-example -p categorize
=== Categorization ===

Text: "The stock market crashed and the economy is in recession with rising debt"
  → economy (5960)

Text: "The new software algorithm uses machine learning and artificial intelligence"
  → technology (10200)

Text: "The patients received treatment at the hospital for the disease"
  → health (8400)

Text: "The president and congress debated the election reform bill"
  → politics (10250)

Text: "The team won the championship game in the football league"
  → sports (11000)

Text: "The research study discovered a new quantum physics theory"
  → science (11300)

=== Summarization ===

Article: "The economy is struggling. Unemployment is rising and the stock market is falling. Interest rate changes affect the market. The weather is nice today. Government spending on the budget continues to increase. Consumer prices and inflation are rising steadily."

Categories:
  economy (7852)

Summary: The economy is struggling. Interest rate changes affect the market. Government spending on the budget continues to increase.

All examples completed successfully!
```

The sentence "The weather is nice today" is correctly omitted — it contains no economy keywords and has a near-zero density score. The three retained sentences are all topically central, they appear in the same order as in the article, and they would make a serviceable abstract for it.


## Wrap-up

You have now seen every stage of a classic NLP pipeline: raw text → tokens → POS tags → entities → category scores → summary sentences. Each stage lives in its own small crate and can be used on its own. The examples keep the crates independent, but their input and output types are compatible enough to connect with small adapters in your own pipeline. All five crates are written in safe Rust with no external dependencies and no runtime file I/O.

This architecture is not just a teaching exercise. The same keyword-weight categorization approach powers production document triage systems that process millions of documents per day. The same extractive summarization logic appears in search result snippets, email digest generators, and legal document reviewers. The ability to inspect and modify the keyword tables gives operators fine-grained control that neural systems simply cannot match.

What comes next is a different kind of AI: algorithms that search and optimize rather than classify. In the following chapters we will implement genetic algorithms, neural networks, and graph search — the classical toolkit that powered AI before the deep learning revolution, and that still solves problems that neural models handle poorly: combinatorial optimization, structured search, and formal reasoning. The same Rust patterns — closures for fitness functions, `Vec<Vec<f64>>` for weight matrices, trait objects for algorithm polymorphism — await us there.
