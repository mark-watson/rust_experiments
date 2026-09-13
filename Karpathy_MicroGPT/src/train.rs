//! Training loop with Adam optimizer and linear LR decay.
//!
//! For each step: tokenize a document, run the GPT forward pass token by
//! token, compute cross-entropy loss, backpropagate, and update parameters.

use crate::gpt::{gpt, make_kv_cache, vsoftmax as gpt_softmax};
use crate::model::{ModelConfig, StateDict};
use crate::value::*;

/// Adam optimizer hyperparameters.
struct AdamConfig {
    lr: f32,    // base learning rate
    beta1: f32, // first moment decay
    beta2: f32, // second moment decay
    eps: f32,   // numerical stability
}

/// Train the model on `docs` for `steps` iterations.
///
/// Each document is a slice of token IDs (with BOS prepended/appended).
/// Prints loss every step.
pub fn run_training(
    sd: &StateDict,
    params: &mut [Value],
    docs: &[Vec<usize>],
    bos: usize,
    cfg: &ModelConfig,
    steps: usize,
) {
    let adam = AdamConfig {
        lr: 0.01,
        beta1: 0.85,
        beta2: 0.99,
        eps: 1e-8,
    };

    assert!(!docs.is_empty(), "need at least one training document");
    assert!(!params.is_empty(), "need at least one parameter");

    let np = params.len();
    let mut m = vec![0.0_f32; np]; // first moment estimates
    let mut v = vec![0.0_f32; np]; // second moment estimates

    for step in 0..steps {
        let doc = &docs[step % docs.len()];

        // Build token sequence: BOS + doc_chars + BOS
        let mut tokens = Vec::with_capacity(doc.len() + 2);
        tokens.push(bos);
        tokens.extend_from_slice(doc);
        tokens.push(bos);

        // Only process up to block_size positions
        let n = cfg.block_size.min(tokens.len() - 1);
        let mut keys = make_kv_cache(cfg.n_layer);
        let mut vals = make_kv_cache(cfg.n_layer);
        let mut losses: Vec<Value> = Vec::with_capacity(n);

        // Forward pass: predict next token at each position
        for pos in 0..n {
            let logits = gpt(tokens[pos], pos, &mut keys, &mut vals, sd, cfg);
            let probs = gpt_softmax(&logits);
            // Cross-entropy loss: -log(p[target])
            let target = tokens[pos + 1];
            losses.push(vneg(&vlog(&probs[target])));
        }

        // Average loss over the block
        let loss = vdiv(&vsum(&losses), &val(n as f32));

        // Backward pass
        backward(&loss);

        // Adam update with linear LR warmdown
        let t_plus_1 = (step + 1) as f32;
        let lr_scale = 1.0 - (step as f32 / steps as f32); // linear decay to 0
        for (i, p) in params.iter().enumerate() {
            let g = p.borrow().grad;
            // Update biased first/second moment estimates
            m[i] = adam.beta1 * m[i] + (1.0 - adam.beta1) * g;
            v[i] = adam.beta2 * v[i] + (1.0 - adam.beta2) * g * g;
            // Bias-corrected moments
            let mh = m[i] / (1.0 - adam.beta1.powf(t_plus_1));
            let vh = v[i] / (1.0 - adam.beta2.powf(t_plus_1));
            // Parameter update
            p.borrow_mut().data -= adam.lr * lr_scale * mh / (vh.sqrt() + adam.eps);
            p.borrow_mut().grad = 0.0; // reset grad for next step
        }

        let loss_val = loss.borrow().data;
        println!("step {:4}/{:4} | loss {:.4}", step + 1, steps, loss_val);
    }
}
