//! Inference / text generation.
//!
//! After training, sample new "names" autoregressively: start from BOS,
//! apply temperature-scaled softmax, draw a token, repeat until BOS appears
//! again (end-of-sequence) or the context window is full.

use crate::gpt::{gpt, make_kv_cache};
use crate::model::{ModelConfig, StateDict};
use rand::Rng;

/// Sample an index from a discrete probability distribution.
fn random_choice(weights: &[f32]) -> usize {
    assert!(
        !weights.is_empty(),
        "cannot sample from an empty distribution"
    );
    let mut rng = rand::rng();
    let total: f32 = weights.iter().sum();
    let mut r: f32 = rng.random::<f32>() * total;
    for (i, &w) in weights.iter().enumerate() {
        r -= w;
        if r <= 0.0 {
            return i;
        }
    }
    weights.len() - 1 // fallback
}

/// Generate `num_samples` new names from the trained model.
///
/// Uses temperature-scaled softmax (temperature = 0.5) for sampling.
pub fn run_inference(
    sd: &StateDict,
    cfg: &ModelConfig,
    bos: usize,
    charset: &str,
    num_samples: usize,
) {
    let temperature: f32 = 0.5;

    println!("\n--- inference (new, hallucinated names) ---");
    for i in 0..num_samples {
        let mut keys = make_kv_cache(cfg.n_layer);
        let mut vals = make_kv_cache(cfg.n_layer);
        let mut tok = bos;
        let mut sample = Vec::new();

        for pos in 0..cfg.block_size {
            // Get logits and apply temperature scaling (no autograd needed)
            let logits = gpt(tok, pos, &mut keys, &mut vals, sd, cfg);
            let scaled: Vec<f32> = logits
                .iter()
                .map(|l| l.borrow().data / temperature)
                .collect();

            // Stable softmax in raw f32
            let mx = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scaled.iter().map(|&v| (v - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps.iter().map(|&e| e / sum).collect();

            tok = random_choice(&probs);
            if tok == bos {
                break; // end-of-sequence
            }
            // Map token index back to character
            if let Some(ch) = charset.chars().nth(tok) {
                sample.push(ch);
            }
        }

        let name: String = sample.into_iter().collect();
        println!("sample {:2}: {}", i + 1, name);
    }
}
