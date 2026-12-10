//! # entities
//!
//! Dictionary-based named entity recognition (NER), ported from Common Lisp `entities`.
//!
//! ## Rust Concepts Covered
//!
//! - **Structs with `#[derive]`**: `Entities` struct with Debug, Default, Clone
//! - **Enums**: `EntityType` enum with Display trait
//! - **`HashMap<String, Vec<EntityType>>`**: Multi-category entity lookup
//! - **`include_str!`**: Compile-time embedding of name lists
//! - **`OnceLock`**: Thread-safe lazy initialization
//! - **Iterators**: Heavy use of iterator combinators
//!
//! ## Algorithm
//!
//! Scans input text with a sliding window, checking each phrase against a
//! dictionary of known entity names. Longer phrases are tried first so that
//! multi-word names (e.g., "New York City") win over their parts.
//!
//! ## Example
//!
//! ```rust
//! use entities::text_to_entities;
//!
//! let result = text_to_entities("Bill Clinton went to Japan");
//! assert_eq!(result.countries, vec!["Japan"]);
//! ```

use std::collections::HashMap;
use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// Embedded data files (compile-time inclusion)
// ---------------------------------------------------------------------------

static CITIES_DATA: &str = include_str!("../data/names.cities");
static COMPANIES_DATA: &str = include_str!("../data/names.companies");
static COUNTRIES_DATA: &str = include_str!("../data/names.countries");
static PEOPLE_DATA: &str = include_str!("../data/names.people");
static PRODUCTS_DATA: &str = include_str!("../data/names.products");
static UNIVERSITIES_DATA: &str = include_str!("../data/names.universities");

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Categories of named entities.
///
/// # Rust Concept: Enums
///
/// Rust enums are algebraic data types — each variant is a distinct value.
/// Combined with `#[derive]` they automatically get useful traits.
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

/// Results of named entity recognition.
///
/// # Rust Concept: `#[derive]` macros
///
/// The `derive` attribute automatically generates implementations
/// for common traits like `Debug`, `Default`, and `Clone`.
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

// ---------------------------------------------------------------------------
// Global entity dictionary
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_entity_map_loads() {
        let dict = dictionary();
        assert!(!dict.names.is_empty(), "Entity map should not be empty");
        assert!(dict.max_words > 3, "Some names are longer than 3 words");
    }

    #[test]
    fn test_country_recognition() {
        let result = text_to_entities("I visited Japan last summer");
        assert!(
            result.countries.iter().any(|c| c == "Japan"),
            "Should find 'Japan' as a country. Got: {:?}",
            result.countries
        );
    }

    #[test]
    fn test_person_recognition() {
        // "Hillary Rodham Clinton" is a 3-word entry in the people data,
        // exercising the longest sliding window.
        let result = text_to_entities("Hillary Rodham Clinton gave a speech");
        assert!(
            result.people.iter().any(|p| p == "Hillary Rodham Clinton"),
            "Should find 'Hillary Rodham Clinton'. Got: {:?}",
            result.people
        );
    }

    #[test]
    fn test_no_entities() {
        let result = text_to_entities("the quick brown fox jumps");
        assert!(result.is_empty(), "Got: {result:?}");
    }

    #[test]
    fn test_punctuation_is_ignored() {
        let result = text_to_entities("Bill Clinton visited Germany, France, and (briefly) Japan.");
        assert_eq!(result.people, vec!["Bill Clinton"]);
        assert_eq!(result.countries, vec!["Germany", "France", "Japan"]);
    }

    #[test]
    fn test_longest_match_wins() {
        let result =
            text_to_entities("The President went to the University of California in San Francisco");
        assert_eq!(result.universities, vec!["University of California"]);
        assert_eq!(result.cities, vec!["San Francisco"]);
    }

    #[test]
    fn test_names_longer_than_three_words() {
        let dict = dictionary();
        let long_name = dict
            .names
            .keys()
            .find(|name| name.split(' ').count() > 3)
            .expect("data contains a name with more than 3 words");
        let text = format!("Yesterday {long_name} was in the news");
        assert!(!text_to_entities(&text).is_empty());
    }

    #[test]
    fn test_empty_input() {
        let result = text_to_entities("");
        assert!(result.is_empty());
    }

    #[test]
    fn test_entities_struct_default() {
        let e = Entities::default();
        assert!(e.is_empty());
    }

    #[test]
    fn test_entity_type_display() {
        let cases = [
            (EntityType::City, "city"),
            (EntityType::Company, "company"),
            (EntityType::Country, "country"),
            (EntityType::Person, "person"),
            (EntityType::Product, "product"),
            (EntityType::University, "university"),
        ];
        for (entity_type, expected) in cases {
            assert_eq!(format!("{entity_type}"), expected);
        }
    }

    #[test]
    fn test_entities_len_matches_is_empty() {
        let empty = Entities::default();
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());
        let result = text_to_entities("I visited Japan last summer");
        assert_eq!(
            result.len(),
            result.cities.len()
                + result.companies.len()
                + result.countries.len()
                + result.people.len()
                + result.products.len()
                + result.universities.len()
        );
        assert!(!result.is_empty());
    }

    #[test]
    fn test_multi_category_text() {
        // Text with multiple entity types
        let result = text_to_entities("Google is based in San Francisco in the United States");
        assert_eq!(result.companies, vec!["Google"]);
        assert_eq!(result.cities, vec!["San Francisco"]);
        assert_eq!(result.countries, vec!["United States"]);
    }
}
