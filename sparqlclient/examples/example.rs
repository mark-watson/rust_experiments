use sparqlclient::{dbpedia_query, wikidata_query, SparqlError, SparqlRow};

/// Print query results, or the error if the query failed.
///
/// Each row is a `HashMap`, whose iteration order is random, so we sort the
/// variable names to get the same output every run.
fn print_results(results: Result<Vec<SparqlRow>, SparqlError>) {
    match results {
        Ok(rows) => {
            println!("Found {} results:", rows.len());
            for (i, row) in rows.iter().enumerate() {
                println!("  [{i}]");
                let mut vars: Vec<&String> = row.keys().collect();
                vars.sort();
                for var in vars {
                    println!("    {var}: {}", row[var]);
                }
            }
        }
        Err(e) => println!("Query error: {e}"),
    }
}

fn main() {
    // === DBpedia Query ===
    println!("=== DBpedia Query ===\n");

    let query = "SELECT ?s ?p WHERE { ?s ?p \"Berlin\"@en } LIMIT 5";
    println!("Query: {query}\n");
    print_results(dbpedia_query(query));

    // === Wikidata Query ===
    println!("\n=== Wikidata Query ===\n");

    // Humans (Q5) with citizenship Germany (Q183) and occupation
    // computer scientist (Q82594).
    let query = r#"SELECT ?item ?itemLabel WHERE {
  ?item wdt:P31 wd:Q5;
        wdt:P27 wd:Q183;
        wdt:P106 wd:Q82594.
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
} LIMIT 5"#;
    println!("Query: (German computer scientists, limit 5)\n");
    print_results(wikidata_query(query));

    println!("\nAll examples completed successfully!");
}
