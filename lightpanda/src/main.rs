//! # lightpanda-cli
//!
//! Command-line tool for fetching JS-rendered web pages with Lightpanda.
//!
//! ## Usage
//!
//! ```bash
//! lightpanda-cli https://example.com
//! lightpanda-cli --format markdown https://markwatson.com/
//! lightpanda-cli --format markdown --obey-robots --links https://markwatson.com/
//! ```

use lightpanda::{extract_links, fetch_url, DumpFormat, FetchOptions, StripMode, WaitUntil};
use std::env;
use std::process;

const USAGE: &str = "\
lightpanda-cli — Fetch JS-rendered web pages with Lightpanda

USAGE:
    lightpanda-cli [OPTIONS] <URL>

OPTIONS:
    --format <FORMAT>       Output format: html, markdown, semantic_tree, semantic_tree_text
                            (default: html)
    --obey-robots           Respect robots.txt
    --wait-until <EVENT>    Wait for: load, domcontentloaded, networkidle, done (default: done)
    --wait-ms <MS>          Wait time in milliseconds (default: lightpanda default)
    --strip <MODES>         Comma-separated strip modes: js, css, ui, full
    --with-base             Add a <base> tag to the output
    --with-frames           Include iframe contents
    --log-level <LEVEL>     Log level: warn, info, error (default: warn)
    --links                 Also print extracted links after the content
    --links-only            Print only the extracted links (implies --format html)
    --help                  Print this help message

ENVIRONMENT:
    LIGHTPANDA_BINARY       Path to the lightpanda binary (default: lightpanda)

EXAMPLES:
    lightpanda-cli https://example.com
    lightpanda-cli --format markdown https://markwatson.com/
    lightpanda-cli --links-only https://markwatson.com/
    lightpanda-cli --format html --strip js,css --obey-robots https://example.com
";

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();

    if args.is_empty() || args.contains(&"--help".to_string()) {
        print!("{USAGE}");
        process::exit(if args.is_empty() { 1 } else { 0 });
    }

    let mut opts = FetchOptions::new();
    let mut show_links = false;
    let mut links_only = false;
    let mut url: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--format" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: --format requires a value");
                    process::exit(1);
                }
                match args[i].parse::<DumpFormat>() {
                    Ok(fmt) => opts = opts.dump(fmt),
                    Err(e) => {
                        eprintln!("Error: {e}");
                        process::exit(1);
                    }
                }
            }
            "--obey-robots" => {
                opts = opts.obey_robots(true);
            }
            "--wait-until" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: --wait-until requires a value");
                    process::exit(1);
                }
                let event = match args[i].as_str() {
                    "load" => WaitUntil::Load,
                    "domcontentloaded" => WaitUntil::DomContentLoaded,
                    "networkidle" => WaitUntil::NetworkIdle,
                    "done" => WaitUntil::Done,
                    other => {
                        eprintln!(
                            "Error: Unknown wait-until event '{other}'. \
                             Expected: load, domcontentloaded, networkidle, done"
                        );
                        process::exit(1);
                    }
                };
                opts = opts.wait_until(event);
            }
            "--wait-ms" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: --wait-ms requires a value");
                    process::exit(1);
                }
                match args[i].parse::<u64>() {
                    Ok(ms) => opts = opts.wait_ms(ms),
                    Err(_) => {
                        eprintln!("Error: --wait-ms requires a number");
                        process::exit(1);
                    }
                }
            }
            "--strip" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: --strip requires a value");
                    process::exit(1);
                }
                let mut modes = Vec::new();
                for part in args[i].split(',') {
                    let mode = match part.trim() {
                        "js" => StripMode::Js,
                        "css" => StripMode::Css,
                        "ui" => StripMode::Ui,
                        "full" => StripMode::Full,
                        other => {
                            eprintln!(
                                "Error: Unknown strip mode '{other}'. \
                                 Expected: js, css, ui, full"
                            );
                            process::exit(1);
                        }
                    };
                    modes.push(mode);
                }
                opts = opts.strip_modes(modes);
            }
            "--with-base" => {
                opts = opts.with_base(true);
            }
            "--with-frames" => {
                opts = opts.with_frames(true);
            }
            "--log-level" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: --log-level requires a value");
                    process::exit(1);
                }
                opts = opts.log_level(&args[i]);
            }
            "--links" => {
                show_links = true;
            }
            "--links-only" => {
                links_only = true;
            }
            arg if arg.starts_with('-') => {
                eprintln!("Error: Unknown option '{arg}'");
                eprintln!("Run with --help for usage.");
                process::exit(1);
            }
            _ => {
                url = Some(args[i].clone());
            }
        }
        i += 1;
    }

    let url = match url {
        Some(u) => u,
        None => {
            eprintln!("Error: No URL provided");
            eprintln!("Run with --help for usage.");
            process::exit(1);
        }
    };

    // For --links-only, always fetch HTML
    if links_only {
        opts = opts.dump(DumpFormat::Html);
    }

    match fetch_url(&url, &opts) {
        Ok(content) => {
            if links_only {
                let links = extract_links(&content);
                if links.is_empty() {
                    eprintln!("No links found.");
                } else {
                    for link in &links {
                        println!("{link}");
                    }
                }
            } else {
                print!("{content}");

                if show_links {
                    // Extract links from the content (works best with HTML format)
                    let links = extract_links(&content);
                    eprintln!("\n--- Links ({} found) ---", links.len());
                    for link in &links {
                        eprintln!("  {link}");
                    }
                }
            }
        }
        Err(e) => {
            eprintln!("Error: {e}");
            process::exit(1);
        }
    }
}
