//! Model weight initialization and parameter storage.
//!
//! Mirrors the Common Lisp `*state-dict*` / `*params*` pattern:
//! - `StateDict` maps string keys → 2D weight matrices (`Vec<Vec<Value>>`).
//! - `params` is a flat Vec of all trainable Values for the optimizer.

use crate::value::{val, Value};
use rand::Rng;
use std::collections::HashMap;

/// 2D weight matrix: rows × cols of autograd Values.
pub type Matrix = Vec<Vec<Value>>;

/// All named weight matrices, keyed by strings like "wte", "layer0.attn_wq", etc.
pub type StateDict = HashMap<String, Matrix>;

/// Sample from N(mean, std) using the Box-Muller transform.
fn random_gauss(rng: &mut impl Rng, mean: f32, std: f32) -> f32 {
    let u1: f32 = rng.random::<f32>().max(1e-15);
    let u2: f32 = rng.random::<f32>();
    mean + std * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

/// Create a (nout × nin) matrix of Values drawn from N(0, std).
/// Every created Value is also pushed into `params` for optimizer tracking.
fn make_matrix(nout: usize, nin: usize, std_dev: f32, params: &mut Vec<Value>) -> Matrix {
    let mut rng = rand::rng();
    (0..nout)
        .map(|_| {
            (0..nin)
                .map(|_| {
                    let v = val(random_gauss(&mut rng, 0.0, std_dev));
                    params.push(v.clone());
                    v
                })
                .collect()
        })
        .collect()
}

/// Hyperparameters that define the model architecture.
pub struct ModelConfig {
    pub vocab_size: usize,
    pub n_layer: usize,
    pub n_embd: usize,
    pub block_size: usize,
    pub n_head: usize,
    pub head_dim: usize,
}

/// Build all model weights and return (state_dict, params).
///
/// Weight keys follow the Lisp naming convention:
/// - `"wte"`, `"wpe"`, `"lm_head"` — embeddings and output projection
/// - `"layer{i}.attn_wq"`, `"layer{i}.attn_wk"`, etc. — per-layer attention
/// - `"layer{i}.mlp_fc1"`, `"layer{i}.mlp_fc2"` — per-layer feed-forward
pub fn init_model(cfg: &ModelConfig) -> (StateDict, Vec<Value>) {
    assert!(cfg.vocab_size > 0, "vocab_size must be positive");
    assert!(cfg.n_layer > 0, "n_layer must be positive");
    assert!(cfg.n_embd > 0, "n_embd must be positive");
    assert!(cfg.block_size > 0, "block_size must be positive");
    assert!(cfg.n_head > 0, "n_head must be positive");
    assert_eq!(
        cfg.head_dim * cfg.n_head,
        cfg.n_embd,
        "head_dim * n_head must equal n_embd"
    );
    let mut sd = StateDict::new();
    let mut params = Vec::new();
    let std_dev = 0.08;

    // Token and position embeddings, output head
    sd.insert(
        "wte".into(),
        make_matrix(cfg.vocab_size, cfg.n_embd, std_dev, &mut params),
    );
    sd.insert(
        "wpe".into(),
        make_matrix(cfg.block_size, cfg.n_embd, std_dev, &mut params),
    );
    sd.insert(
        "lm_head".into(),
        make_matrix(cfg.vocab_size, cfg.n_embd, std_dev, &mut params),
    );

    // Per-layer attention + MLP weights
    for i in 0..cfg.n_layer {
        for name in &["attn_wq", "attn_wk", "attn_wv", "attn_wo"] {
            let key = format!("layer{}.{}", i, name);
            sd.insert(
                key,
                make_matrix(cfg.n_embd, cfg.n_embd, std_dev, &mut params),
            );
        }
        let key1 = format!("layer{}.mlp_fc1", i);
        let key2 = format!("layer{}.mlp_fc2", i);
        sd.insert(
            key1,
            make_matrix(4 * cfg.n_embd, cfg.n_embd, std_dev, &mut params),
        );
        sd.insert(
            key2,
            make_matrix(cfg.n_embd, 4 * cfg.n_embd, std_dev, &mut params),
        );
    }

    (sd, params)
}
