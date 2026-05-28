//! Example: fetch a URL and display results, matching the Common Lisp `demo-fetch`.

use lightpanda::{extract_links, fetch_url, DumpFormat, FetchOptions};

fn main() {
    let url = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "https://markwatson.com/".to_string());

    println!("\n=== Fetch demo: {url} ===\n");

    // 1. Fetch as HTML
    println!("--- HTML fetch ---");
    match fetch_url(&url, &FetchOptions::default()) {
        Ok(html) => {
            println!("Received {} bytes of HTML.", html.len());
            let preview_len = html.len().min(500);
            println!("First {preview_len} chars:\n{}\n", &html[..preview_len]);

            let links = extract_links(&html);
            println!("Found {} link(s):", links.len());
            for link in &links {
                println!("  {link}");
            }
        }
        Err(e) => eprintln!("HTML fetch failed: {e}"),
    }

    // 2. Fetch as Markdown
    println!("\n--- Markdown fetch ---");
    let opts = FetchOptions::new().dump(DumpFormat::Markdown);
    match fetch_url(&url, &opts) {
        Ok(md) => {
            let preview_len = md.len().min(500);
            println!(
                "Received {} bytes of Markdown.\nFirst {preview_len} chars:\n{}\n",
                md.len(),
                &md[..preview_len]
            );
        }
        Err(e) => eprintln!("Markdown fetch failed: {e}"),
    }

    println!("All examples completed successfully!");
}
