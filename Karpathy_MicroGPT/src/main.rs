//! microGPT binary — loads data, trains, and generates names.
//!
//! Usage: place `names.txt` alongside the binary (or in the working dir)
//! and run with `cargo run -p microgpt --release`.

use microgpt::infer::run_inference;
use microgpt::model::{init_model, ModelConfig};
use microgpt::train::run_training;

use std::collections::BTreeSet;
use std::fs;

use rand::seq::SliceRandom;

fn main() {
    // --- Load and shuffle the corpus ---
    // Accept names.txt from the working directory (bare `cargo run` inside
    // the crate dir) or fall back to the crate directory so that
    // `cargo run -p microgpt` also works from the workspace root.
    let raw = fs::read_to_string("names.txt")
        .or_else(|_| fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/names.txt")))
        .expect("Could not read names.txt — place it in the working directory");
    let mut docs: Vec<&str> = raw
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();

    let mut rng = rand::rng();
    docs.shuffle(&mut rng);
    println!("num docs: {}", docs.len());

    // --- Build character vocabulary (sorted for determinism) ---
    let mut charset_set = BTreeSet::new();
    for doc in &docs {
        for ch in doc.chars() {
            charset_set.insert(ch);
        }
    }
    let charset: String = charset_set.into_iter().collect();
    let bos = charset.len(); // BOS/EOS token is one past the last char
    let vocab_size = bos + 1;
    println!("vocab size: {}", vocab_size);

    // --- Model hyperparameters (match the Lisp defaults) ---
    let cfg = ModelConfig {
        vocab_size,
        n_layer: 1,
        n_embd: 16,
        block_size: 16,
        n_head: 4,
        head_dim: 4, // n_embd / n_head
    };

    // --- Initialize model ---
    let (sd, mut params) = init_model(&cfg);
    println!("num params: {}", params.len());

    // --- Tokenize documents: map each char to its index in charset ---
    let token_docs: Vec<Vec<usize>> = docs
        .iter()
        .map(|doc| {
            doc.chars()
                .map(|ch| charset.find(ch).expect("char not in vocab"))
                .collect()
        })
        .collect();

    // --- Train (override with MICROGPT_STEPS for quick smoke runs) ---
    let steps: usize = std::env::var("MICROGPT_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1000);
    run_training(&sd, &mut params, &token_docs, bos, &cfg, steps);

    // --- Generate new names ---
    run_inference(&sd, &cfg, bos, &charset, 20);
}
