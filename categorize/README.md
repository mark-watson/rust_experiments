# categorize

Text categorization and extractive summarization, ported from Common Lisp `categorize_summarize`.

## Rust Concepts Covered

| Concept | Where |
|---------|-------|
| `sort_by` with closures | Sorting `CategoryScore` and `SentenceScore` by `f64` |
| `f64::total_cmp` | NaN-safe float comparison (Rust idiom) |
| `Vec::retain` | In-place filtering of scores below threshold |
| `HashMap<String, f64>` | Keyword weight maps for each category |
| `filter_map` | Combined filter + map in iterator chain |
| `Into` / `.into()` | String conversion with `"text".into()` |
| Closures | Scoring lambdas, sort comparators, filters |

## Algorithm

### Categorization
1. For each category, sum keyword weights matching input words
2. Sort categories by total score (descending)
3. Filter out categories scoring below half the top score

### Summarization
1. Build combined weight map from matched categories
2. Score each sentence by keyword density
3. Return top 3 sentences by score

## API

| Function | Description |
|----------|-------------|
| `default_categories()` | Built-in 6-category keyword set |
| `categorize(words, categories)` | Score words against categories |
| `summarize(words, scores, categories)` | Extractive summarization |

## Build & Test

```bash
cargo test -p categorize
```

## Source

Ported from [loving-common-lisp/src/categorize_summarize](https://github.com/mark-watson/loving-common-lisp).

## License

Copyright Mark Watson. Apache 2 License.
