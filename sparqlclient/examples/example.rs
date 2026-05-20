use sparqlclient::{dbpedia_query, wikidata_query};

fn main() {
    // === DBpedia Query ===
    println!("=== DBpedia Query ===\n");

    let query = "SELECT ?s ?p WHERE { ?s ?p \"Berlin\"@en } LIMIT 5";
    println!("Query: {query}\n");

    match dbpedia_query(query) {
        Ok(results) => {
            println!("Found {} results:", results.len());
            for (i, row) in results.iter().enumerate() {
                println!("  [{i}]");
                for (var, val) in row {
                    println!("    {var}: {val}");
                }
            }
        }
        Err(e) => println!("DBpedia error: {e}"),
    }

    // === Wikidata Query ===
    println!("\n=== Wikidata Query ===\n");

    let query = r#"SELECT ?item ?itemLabel WHERE {
  ?item wdt:P31 wd:Q5;
        wdt:P27 wd:Q183;
        wdt:P106 wd:Q82594.
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
} LIMIT 5"#;
    println!("Query: (German computer scientists, limit 5)\n");

    match wikidata_query(query) {
        Ok(results) => {
            println!("Found {} results:", results.len());
            for (i, row) in results.iter().enumerate() {
                println!("  [{i}]");
                for (var, val) in row {
                    println!("    {var}: {val}");
                }
            }
        }
        Err(e) => println!("Wikidata error: {e}"),
    }

    println!("\nAll examples completed successfully!");
}
