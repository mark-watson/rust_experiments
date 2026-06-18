# NLP: Named Entity Recognition

Named Entity Recognition (NER) is the process of identifying and categorizing key entities in unstructured text (such as names of people, companies, countries, cities, or products). While modern applications often rely on massive deep learning models for NER, a dictionary-based system is fast, deterministic, consumes almost no memory, and is surprisingly effective for structured documents.

In this chapter, we build a dictionary-based NER system using a sliding window algorithm. This project is ported from the Common Lisp `entities` library. It embeds lookup files at compile time and structures identified entities into clean, typed lists.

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

We embed six name files containing cities, companies, countries, people, products, and universities using the `include_str!` macro:

```rust
static CITIES_DATA: &str = include_str!("../data/names.cities");
static COMPANIES_DATA: &str = include_str!("../data/names.companies");
static COUNTRIES_DATA: &str = include_str!("../data/names.countries");
static PEOPLE_DATA: &str = include_str!("../data/names.people");
static PRODUCTS_DATA: &str = include_str!("../data/names.products");
static UNIVERSITIES_DATA: &str = include_str!("../data/names.universities");
```

We represent the entity categories using a Rust enum:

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

We store the NER results in a struct that derives `Default` so it can be easily initialized empty:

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


## The Sliding Window NER Algorithm

A single word can refer to an entity (e.g. "Japan"), but many entities consist of multiple words (e.g. "San Francisco" or "Bill Clinton"). If we only matched individual words, we would fail to recognize these multi-word entities or split them incorrectly.

To solve this, we parse the text into a list of words, and at each position, we check three sliding windows:
1. A **3-word window** (e.g. "New York City")
2. A **2-word window** (e.g. "San Francisco")
3. A **1-word window** (e.g. "Google")

Checking the longest window first allows us to match multi-word names before matching individual sub-words.

Here is the implementation of the sliding window matching algorithm:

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

pub fn text_to_entities(text: &str) -> Entities {
    let words: Vec<&str> = text.split_whitespace().collect();
    entities_from_words(&words)
}

pub fn entities_from_words(words: &[&str]) -> Entities {
    let entity_map = get_entity_map();
    let mut result = Entities::default();
    let len = words.len();

    for i in 0..len {
        // 3-word window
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

### Rust Concept: `Entry` API for HashMaps

In `load_data`, we use the `map.entry(key)` API. This is an idiomatic Rust pattern for updating maps. Instead of doing two lookups (checking if a key exists, then inserting or updating), the `Entry` API does a single lookup and returns an entry handle:

```rust
map.entry(name.to_string())
    .or_default() // inserts a default Vec if the key doesn't exist
    .push(entity_type); // appends to the vector
```

This makes the code both more readable and more efficient by avoiding redundant hashing operations.


## Running the Example

The example program (`examples/example.rs`) demonstrates NER extraction over different types of inputs:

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


## Wrap-up

The **entities** crate shows:

- Implementing a fast, multi-word matching system using a **sliding window** parser.
- Grouping values dynamically inside standard library `HashMap` and `Vec` structures.
- Utilizing the HashMap `Entry` API to perform safe lookups and updates in a single statement.

Now that we can extract tokens, part-of-speech tags, and entities, we can build a categorization and summarization engine in the next chapter.
