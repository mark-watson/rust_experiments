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
