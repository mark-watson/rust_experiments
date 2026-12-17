# NLP: Named Entity Recognition

A document does not just contain words — it contains references to the real world. Names of people, companies, cities, countries, and products are the nouns that anchor a document to actual entities, events, and relationships. **Named Entity Recognition (NER)** is the task of identifying these references and classifying them by type.

NER is one of the most commercially valuable NLP capabilities. Financial firms use it to monitor every news article mentioning portfolio companies. Intelligence analysts use it to track geopolitical relationships in foreign-language documents. Legal teams use it to identify parties, jurisdictions, and statutes across thousands of contracts. Search engines use it to build entity-centric indexes that answer "who did what" rather than just "which documents contain these words."

Modern state-of-the-art NER uses transformer models fine-tuned on annotated corpora. BERT-based systems achieve F1 scores above 90% on the CoNLL-2003 benchmark by learning rich contextual representations of how entity mentions appear across millions of sentences. But transformer models are large, slow, and opaque — they require GPU hardware for practical throughput, and they give no explanation for why a particular word was labeled a person versus a company.

Dictionary-based NER occupies a different point in the tradeoff space: it is fast, deterministic, completely transparent, and surprisingly effective for well-defined domains. If you know exactly which people, companies, and cities your system needs to recognize — and you have a good dictionary — rule-based NER has several advantages over statistical models. False positives are easy to audit and remove. New entities can be added by editing a text file. The system degrades gracefully as the dictionary grows. And unlike a neural model, it will never hallucinate an entity that does not exist in its vocabulary.

In this chapter we build a dictionary-based NER system using a sliding window algorithm. This project is ported from the Common Lisp `entities` library.

The source code for this chapter is in the **entities** crate.


## Crate Dependencies

The **entities** crate relies exclusively on the Rust standard library:

```toml
[package]
name = "entities"
version = "0.1.0"
edition = "2021"
```


## Embedded Lexicons and Categories

We embed six name files at compile time using `include_str!`, covering the entity types most relevant to the news, business, and knowledge graph domains this book targets:

```rust
static CITIES_DATA: &str = include_str!("../data/names.cities");
static COMPANIES_DATA: &str = include_str!("../data/names.companies");
static COUNTRIES_DATA: &str = include_str!("../data/names.countries");
static PEOPLE_DATA: &str = include_str!("../data/names.people");
static PRODUCTS_DATA: &str = include_str!("../data/names.products");
static UNIVERSITIES_DATA: &str = include_str!("../data/names.universities");
```

These files are plain text, one entity name per line. Adding "OpenAI" to the companies dictionary means editing `names.companies` and recompiling — no model retraining, no annotation, no GPU. The flip side is that the dictionary is only as good as its data: when preparing this edition we found and removed scraping artifacts such as `155px` and a truncated `University of` entry, and added major countries (Germany, France, the United States, China, and others) that were missing. With dictionary-based NER, auditing the data files is part of the job.

We represent entity types using a Rust enum, which becomes the type-safe vocabulary for all NER results in this crate:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EntityType {
    City,
    Company,
    Country,
    Person,
    Product,
    University,
}

impl std::fmt::Display for EntityType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EntityType::City => write!(f, "city"),
            EntityType::Company => write!(f, "company"),
            EntityType::Country => write!(f, "country"),
            EntityType::Person => write!(f, "person"),
            EntityType::Product => write!(f, "product"),
            EntityType::University => write!(f, "university"),
        }
    }
}
```

Implementing `Display` on the enum lets us use `format!("{entity_type}")` anywhere we need a human-readable label — in log output, JSON serialization, or HTML rendering. The `PartialEq + Eq + Hash` derives let `EntityType` values serve as `HashMap` keys or members of `HashSet`s, which becomes useful when deduplicating results.

NER results are stored in a struct that derives `Default` so it can be initialized as an empty record:

```rust
#[derive(Debug, Default, Clone)]
pub struct Entities {
    pub cities: Vec<String>,
    pub companies: Vec<String>,
    pub countries: Vec<String>,
    pub people: Vec<String>,
    pub products: Vec<String>,
    pub universities: Vec<String>,
}

impl Entities {
    /// Total number of recognized entity mentions across all categories.
    pub fn len(&self) -> usize {
        self.cities.len()
            + self.companies.len()
            + self.countries.len()
            + self.people.len()
            + self.products.len()
            + self.universities.len()
    }

    /// Check if any entities were found.
    pub fn is_empty(&self) -> bool {
        self.cities.is_empty()
            && self.companies.is_empty()
            && self.countries.is_empty()
            && self.people.is_empty()
            && self.products.is_empty()
            && self.universities.is_empty()
    }
}
```

`#[derive(Default)]` generates a `Default` implementation that creates an `Entities` with all six `Vec` fields initialized to empty vectors. Callers can write `let result = Entities::default()` and then populate whichever fields they need. The `is_empty` method provides a convenient guard for the common case of checking whether any entities were found at all, and `len` counts mentions across all six categories. (Clippy, Rust's linter, expects a type with a public `len` to also offer `is_empty`.)


## The Sliding Window NER Algorithm

The central challenge in NER is multi-word entities. "San Francisco" is one entity, not two. "Bill Clinton" is one person, not a first name followed by an unrelated surname. "University of California" is one institution. If we only match individual tokens, we will miss all multi-word entities or — worse — partially match them and produce incorrect results.

The standard solution is a **sliding window** that checks spans of words from the longest to the shortest. At each position, we try to match the longest window first — as long as the longest name in the dictionary, which is eight words. If a phrase matches, we record it and advance past all of its words. If not, we try the next shorter window, down to a single word. This greedy longest-match strategy avoids the most common errors in multi-word entity recognition: "New York City" is reported once, not also as "New York" and "York".

Our entity dictionary is built once and stored in a `HashMap` that maps entity names (case-sensitive strings) to lists of entity types. A single name may appear in multiple dictionaries — "Guatemala" is both a city and a country. Alongside the map we store `max_words`, the length of the longest name, which tells the search how large a window to try.

Text from real documents has punctuation attached to words: "Japan." at the end of a sentence, "(Google)" in parentheses. To make those match the dictionary, we *normalize* both sides the same way, stripping non-alphanumeric characters from the start and end of every word. Interior punctuation such as the `&` in "AT&T" is kept. The `Entry` API populates the map efficiently:

```rust
use std::collections::HashMap;
use std::sync::OnceLock;

/// The entity dictionary built from the embedded name files.
struct Dictionary {
    /// Normalized name → list of entity types.
    ///
    /// A single name can belong to multiple categories (e.g., "Apple" could
    /// be both a company and a product).
    names: HashMap<String, Vec<EntityType>>,
    /// Number of words in the longest name. This is the largest sliding
    /// window we ever need to try.
    max_words: usize,
}

static DICTIONARY: OnceLock<Dictionary> = OnceLock::new();

/// Strip punctuation from the start and end of a word, so that
/// `"Japan."` and `"(Google)"` become `"Japan"` and `"Google"`.
///
/// The same normalization is applied to both the dictionary names and the
/// input text, so they always compare equal when they should.
fn normalize_word(word: &str) -> &str {
    word.trim_matches(|c: char| !c.is_alphanumeric())
}

/// Normalize a multi-word phrase: normalize each word, drop words that were
/// pure punctuation, and join the rest with single spaces.
fn normalize_phrase(phrase: &str) -> String {
    phrase
        .split_whitespace()
        .map(normalize_word)
        .filter(|w| !w.is_empty())
        .collect::<Vec<&str>>()
        .join(" ")
}

/// Add every name in one embedded data file (one name per line) to the map.
fn load_data(map: &mut HashMap<String, Vec<EntityType>>, data: &str, entity_type: EntityType) {
    for line in data.lines() {
        let name = normalize_phrase(line);
        if !name.is_empty() {
            // The `entry` API: get the existing Vec for this name, or insert
            // an empty one -- all with a single hash lookup.
            let types = map.entry(name).or_default();
            // Some data files list the same name twice; record it only once.
            if !types.contains(&entity_type) {
                types.push(entity_type);
            }
        }
    }
}

/// Get (building on first use) the global entity dictionary.
fn dictionary() -> &'static Dictionary {
    DICTIONARY.get_or_init(|| {
        let mut names = HashMap::new();
        load_data(&mut names, CITIES_DATA, EntityType::City);
        load_data(&mut names, COMPANIES_DATA, EntityType::Company);
        load_data(&mut names, COUNTRIES_DATA, EntityType::Country);
        load_data(&mut names, PEOPLE_DATA, EntityType::Person);
        load_data(&mut names, PRODUCTS_DATA, EntityType::Product);
        load_data(&mut names, UNIVERSITIES_DATA, EntityType::University);

        let max_words = names
            .keys()
            .map(|name| name.split(' ').count())
            .max()
            .unwrap_or(1);

        Dictionary { names, max_words }
    })
}
```

### Rust Concept: The `Entry` API for HashMaps

In `load_data`, `map.entry(name).or_default()` is the idiomatic way to get at a map value that may or may not exist yet. (We then check `contains` before pushing, because a few names appear twice in the same data file.) Without the Entry API, this would require two lookups:

```rust
// Naive approach — two map lookups
if map.contains_key(&name) {
    map.get_mut(&name).unwrap().push(entity_type);
} else {
    map.insert(name, vec![entity_type]);
}
```

The Entry API does a single lookup and returns a handle that lets us either use the existing value or insert a default:

```rust
map.entry(name)        // one lookup
    .or_default()      // insert Vec::new() if not present
    .push(entity_type); // append to the Vec (existing or newly created)
```

This is both more efficient (one hash computation) and more expressive (the intent — "append to this entry, creating it if necessary" — is stated in one chain).

Also note that `normalize_word` returns a `&str` that borrows from its input: trimming never needs to copy, it just narrows the view.

The sliding window search implements the greedy longest-match logic:

```rust
/// Perform named entity recognition on a text string.
///
/// Splits the input on whitespace, strips surrounding punctuation from each
/// word, and then calls [`entities_from_words`].
///
/// # Examples
///
/// ```
/// let result = entities::text_to_entities("Bill Clinton went to Japan.");
/// assert_eq!(result.people, vec!["Bill Clinton"]);
/// assert_eq!(result.countries, vec!["Japan"]);
/// ```
pub fn text_to_entities(text: &str) -> Entities {
    let words: Vec<&str> = text
        .split_whitespace()
        .map(normalize_word)
        .filter(|w| !w.is_empty())
        .collect();
    entities_from_words(&words)
}

/// Perform NER on a pre-tokenized slice of words.
///
/// Uses a greedy *longest match first* sliding window: at each position we
/// try the longest possible phrase, then shorter ones, down to a single
/// word. When a phrase matches we record it and skip past all of its words,
/// so "New York City" is reported once rather than also as "New York" and
/// "York".
pub fn entities_from_words(words: &[&str]) -> Entities {
    let dict = dictionary();
    let mut result = Entities::default();

    let mut i = 0;
    while i < words.len() {
        // Never look past the end of the input.
        let longest = dict.max_words.min(words.len() - i);

        // Try window sizes longest..=1 and stop at the first match.
        let mut matched_len = 0;
        for n in (1..=longest).rev() {
            let phrase = words[i..i + n].join(" ");
            if let Some(types) = dict.names.get(&phrase) {
                add_entities(&mut result, &phrase, types);
                matched_len = n;
                break;
            }
        }

        // Skip the matched words, or move ahead one word if nothing matched.
        i += matched_len.max(1);
    }

    result
}

/// Add an entity name to the appropriate category vectors.
fn add_entities(result: &mut Entities, name: &str, types: &[EntityType]) {
    for entity_type in types {
        let list = match entity_type {
            EntityType::City => &mut result.cities,
            EntityType::Company => &mut result.companies,
            EntityType::Country => &mut result.countries,
            EntityType::Person => &mut result.people,
            EntityType::Product => &mut result.products,
            EntityType::University => &mut result.universities,
        };
        list.push(name.to_string());
    }
}
```

A few details are worth tracing:

- `words[i..i + n]` is a *slice* of `n` consecutive words starting at position `i`, and `.join(" ")` turns it into a phrase like `"University of California"` for the map lookup.
- `(1..=longest).rev()` counts down from the longest window to 1, so longer names always win.
- `dict.max_words.min(words.len() - i)` keeps the window from running past the end of the input. Without it, the slice `words[i..i + n]` would panic.
- After a match we `break` out of the window loop, then advance `i` by the number of matched words. `matched_len.max(1)` means "move ahead at least one word" when nothing matched.

In `add_entities`, the `match` evaluates to a *mutable reference* to the right `Vec` (`&mut result.cities` and so on), so the single `list.push(...)` line works for every category. The phrase "University of California in San Francisco" matches "University of California" at position 0, skips those three words, and then matches "San Francisco" at position 4 — both entities are captured, and neither is broken into fragments.


## Running the Example

```rust
use entities::text_to_entities;

fn main() {
    let texts = [
        "Bill Clinton visited Germany and France",
        "Google and Microsoft are based in the United States",
        "The President went to the University of California in San Francisco",
    ];

    for text in &texts {
        println!("=== Input ===");
        println!("\"{text}\"\n");

        let result = text_to_entities(text);

        if !result.people.is_empty() {
            println!("  People:       {:?}", result.people);
        }
        if !result.countries.is_empty() {
            println!("  Countries:    {:?}", result.countries);
        }
        if !result.cities.is_empty() {
            println!("  Cities:       {:?}", result.cities);
        }
        if !result.companies.is_empty() {
            println!("  Companies:    {:?}", result.companies);
        }
        if !result.universities.is_empty() {
            println!("  Universities: {:?}", result.universities);
        }
        if !result.products.is_empty() {
            println!("  Products:     {:?}", result.products);
        }

        if result.is_empty() {
            println!("  (no entities found)");
        }
        println!();
    }

    println!("All examples completed successfully!");
}
```

Run it using Cargo:

```bash
$ cargo run --example entities-example -p entities
=== Input ===
"Bill Clinton visited Germany and France"

  People:       ["Bill Clinton"]
  Countries:    ["Germany", "France"]

=== Input ===
"Google and Microsoft are based in the United States"

  Countries:    ["United States"]
  Companies:    ["Google", "Microsoft"]

=== Input ===
"The President went to the University of California in San Francisco"

  Cities:       ["San Francisco"]
  Universities: ["University of California"]

All examples completed successfully!
```

"Bill Clinton" is correctly recognized as a single two-word entity rather than two separate words. "United States" resolves as a country despite being two words. "University of California" matches a three-word window, and "San Francisco" matches a two-word window later in the same sentence — both are captured. The word "President" is not in any dictionary, so it is ignored.


## Wrap-up

Dictionary-based NER is not a relic — it is a workhorse. The same sliding-window architecture used here powers entity recognizers in major commercial information extraction systems that have been in production for decades. The advantage is not accuracy on every possible sentence; it is **precision on known entities**: the system will never invent an entity it has not seen. In domains where the entity vocabulary is well-defined — commodity names in trading systems, drug names in pharmacovigilance, company names in financial analysis — that precision is invaluable.

The Rust patterns in this chapter — `OnceLock` for thread-safe lazy initialization of the shared entity map, the `Entry` API for efficient multi-type dictionary loading, `#[derive(Default)]` for zero-boilerplate struct initialization — form a toolkit you will apply again and again in systems that need fast, concurrent lookups against large in-memory data structures.

We now have a pipeline with three stages: tokenize text into words, assign a POS tag to each word, identify which words (alone or in combination) refer to known entities. The next chapter adds the fourth stage: given the full token stream with its tags and entities, what is this document *about*, and which of its sentences best summarize its content?
