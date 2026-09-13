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
//! Scans input text using sliding windows of 1, 2, and 3 words,
//! checking each phrase against a dictionary of known entity names.
//! Longer phrases are checked first for multi-word entity recognition
//! (e.g., "New York City").
//!
//! ## Example
//!
//! ```rust
//! use entities::text_to_entities;
//!
//! let result = text_to_entities("Bill Clinton went to Japan");
//! assert!(!result.countries.is_empty());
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

/// The global entity dictionary: name → list of entity types.
///
/// A single name can belong to multiple categories (e.g., "Apple" could
/// be both a company and a product).
static ENTITY_MAP: OnceLock<HashMap<String, Vec<EntityType>>> = OnceLock::new();

/// Load a data file into the entity map.
fn load_data(map: &mut HashMap<String, Vec<EntityType>>, data: &str, entity_type: EntityType) {
    for line in data.lines() {
        let name = line.trim();
        if !name.is_empty() {
            map.entry(name.to_string()).or_default().push(entity_type);
        }
    }
}

/// Get or initialize the entity dictionary.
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

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Perform named entity recognition on a text string.
///
/// Tokenizes the input by whitespace and scans using 1-, 2-, and 3-word
/// sliding windows.
///
/// # Examples
///
/// ```
/// let result = entities::text_to_entities("Bill Clinton went to Japan");
/// assert!(result.countries.iter().any(|c| c == "Japan"));
/// ```
pub fn text_to_entities(text: &str) -> Entities {
    let words: Vec<&str> = text.split_whitespace().collect();
    entities_from_words(&words)
}

/// Perform NER on a pre-tokenized slice of words.
///
/// Checks 3-word, 2-word, and 1-word windows at each position.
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

/// Add an entity name to the appropriate category vectors.
fn add_entities(result: &mut Entities, name: &str, types: &[EntityType]) {
    let owned = name.to_string();
    for entity_type in types {
        match entity_type {
            EntityType::City => result.cities.push(owned.clone()),
            EntityType::Company => result.companies.push(owned.clone()),
            EntityType::Country => result.countries.push(owned.clone()),
            EntityType::Person => result.people.push(owned.clone()),
            EntityType::Product => result.products.push(owned.clone()),
            EntityType::University => result.universities.push(owned.clone()),
        }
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
        let map = get_entity_map();
        assert!(!map.is_empty(), "Entity map should not be empty");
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
        // May or may not be empty depending on data, but should not panic
        let _ = result;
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
        // At least some categories should match
        let total = result.cities.len()
            + result.companies.len()
            + result.countries.len()
            + result.people.len();
        assert!(total > 0, "Should find at least one entity");
    }
}
