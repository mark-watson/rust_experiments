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

These files are plain text, one entity name per line. Adding "OpenAI" to the companies dictionary means editing `names.companies` and recompiling — no model retraining, no annotation, no GPU.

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

`#[derive(Default)]` generates a `Default` implementation that creates an `Entities` with all six `Vec` fields initialized to empty vectors. Callers can write `let result = Entities::default()` and then populate whichever fields they need. The `is_empty` method provides a convenient guard for the common case of checking whether any entities were found at all.


## The Sliding Window NER Algorithm

The central challenge in NER is multi-word entities. "San Francisco" is one entity, not two. "Bill Clinton" is one person, not a first name followed by an unrelated surname. "University of California" is one institution. If we only match individual tokens, we will miss all multi-word entities or — worse — partially match them and produce incorrect results.

The standard solution is a **sliding window** that checks every possible span of words from the longest to the shortest. At each position, we try to match the longest window first. If a three-word phrase matches, we record it and conceptually advance past it. If not, we check the two-word window, then the one-word window. This greedy longest-match strategy avoids the most common errors in multi-word entity recognition.

Our entity dictionary is built once and stored in a `HashMap` that maps entity names (case-sensitive strings) to lists of entity types. A single name may appear in multiple dictionaries — "Apple" is both a company and a product. The `Entry` API populates this structure efficiently:

```rust
use std::collections::HashMap;
use std::sync::OnceLock;

static ENTITY_MAP: OnceLock<HashMap<String, Vec<EntityType>>> = OnceLock::new();

fn get_entity_map() -> &'static HashMap<String, Vec<EntityType>> {
    ENTITY_MAP.get_or_init(|| {
        let mut map = HashMap::new();
        load_data(&mut map, CITIES_DATA, EntityType::City);
        load_data(&mut map, COMPANIES_DATA, EntityType::Company);
        load_data(&mut map, COUNTRIES_DATA, EntityType::Country);
        load_data(&mut map, PEOPLE_DATA, EntityType::Person);
        load_data(&mut map, PRODUCTS_DATA, EntityType::Product);
        load_data(&mut map, UNIVERSITIES_DATA, EntityType::University);
        map
    })
}

fn load_data(map: &mut HashMap<String, Vec<EntityType>>, data: &str, entity_type: EntityType) {
    for line in data.lines() {
        let name = line.trim();
        if !name.is_empty() {
            map.entry(name.to_string())
                .or_default()
                .push(entity_type);
        }
    }
}
```

### Rust Concept: The `Entry` API for HashMaps

In `load_data`, `map.entry(name.to_string()).or_default().push(entity_type)` is the idiomatic way to append to a map value that may or may not exist yet. Without the Entry API, this would require two lookups:

```rust
// Naive approach — two map lookups
if map.contains_key(&name) {
    map.get_mut(&name).unwrap().push(entity_type);
} else {
    map.insert(name.to_string(), vec![entity_type]);
}
```

The Entry API does a single lookup and returns a handle that lets us either use the existing value or insert a default:

```rust
map.entry(name.to_string())  // one lookup
    .or_default()            // insert Vec::new() if not present
    .push(entity_type);      // append to the Vec (owned or newly created)
```

This is both more efficient (one hash computation) and more expressive (the intent — "append to this entry, creating it if necessary" — is stated in one chain).

The sliding window search implements the three-window matching logic:

```rust
pub fn text_to_entities(text: &str) -> Entities {
    let words: Vec<&str> = text.split_whitespace().collect();
    entities_from_words(&words)
}

pub fn entities_from_words(words: &[&str]) -> Entities {
    let entity_map = get_entity_map();
    let mut result = Entities::default();
    let len = words.len();

    for i in 0..len {
        // 3-word window — checked first (longest match wins)
        if i + 2 < len {
            let phrase = format!("{} {} {}", words[i], words[i + 1], words[i + 2]);
            if let Some(types) = entity_map.get(&phrase) {
                add_entities(&mut result, &phrase, types);
            }
        }

        // 2-word window
        if i + 1 < len {
            let phrase = format!("{} {}", words[i], words[i + 1]);
            if let Some(types) = entity_map.get(&phrase) {
                add_entities(&mut result, &phrase, types);
            }
        }

        // 1-word window
        let word = words[i];
        if let Some(types) = entity_map.get(word) {
            add_entities(&mut result, word, types);
        }
    }

    result
}

fn add_entities(result: &mut Entities, name: &str, types: &[EntityType]) {
    for entity_type in types {
        let name = name.to_string();
        match entity_type {
            EntityType::City => result.cities.push(name),
            EntityType::Company => result.companies.push(name),
            EntityType::Country => result.countries.push(name),
            EntityType::Person => result.people.push(name),
            EntityType::Product => result.products.push(name),
            EntityType::University => result.universities.push(name),
        }
    }
}
```

Note that this implementation checks all windows at every position — it does not advance `i` after a match. This intentional design means overlapping entities can both be detected. The phrase "University of California San Francisco" will match "University of California" at position 0 and "San Francisco" at position 3 in separate passes, correctly recording both the university and the city. In a strict greedy longest-match system, the longer match would consume the tokens and prevent the shorter match — which would be incorrect here.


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
        println!();
    }
}
```

Run it using Cargo:

```bash
$ cargo run --example example -p entities
=== Input ===
"Bill Clinton visited Germany and France"

  People:       ["Bill Clinton"]
  Countries:    ["Germany", "France"]

=== Input ===
"Google and Microsoft are based in the United States"

  Companies:    ["Google", "Microsoft"]
  Countries:    ["United States"]

=== Input ===
"The President went to the University of California in San Francisco"

  Cities:       ["San Francisco"]
  Universities: ["University of California"]
```

"Bill Clinton" is correctly recognized as a single two-word entity rather than two separate words. "United States" resolves as a country despite being two words. "University of California" matches the three-word window, and "San Francisco" matches the two-word window at a different position in the same sentence — both are captured.


## Wrap-up

Dictionary-based NER is not a relic — it is a workhorse. The same sliding-window architecture used here powers entity recognizers in major commercial information extraction systems that have been in production for decades. The advantage is not accuracy on every possible sentence; it is **precision on known entities**: the system will never invent an entity it has not seen. In domains where the entity vocabulary is well-defined — commodity names in trading systems, drug names in pharmacovigilance, company names in financial analysis — that precision is invaluable.

The Rust patterns in this chapter — `OnceLock` for thread-safe lazy initialization of the shared entity map, the `Entry` API for efficient multi-type dictionary loading, `#[derive(Default)]` for zero-boilerplate struct initialization — form a toolkit you will apply again and again in systems that need fast, concurrent lookups against large in-memory data structures.

We now have a pipeline with three stages: tokenize text into words, assign a POS tag to each word, identify which words (alone or in combination) refer to known entities. The next chapter adds the fourth stage: given the full token stream with its tags and entities, what is this document *about*, and which of its sentences best summarize its content?
