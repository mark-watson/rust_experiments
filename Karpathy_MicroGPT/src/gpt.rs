//! Transformer forward pass — the GPT architecture.
//!
//! Implements: embedding lookup → RMSNorm → multi-head self-attention
//! (with KV-cache) → residual → MLP → output logits.

use crate::model::{Matrix, ModelConfig, StateDict};
use crate::value::*;

/// Linear projection: y = W · x (matrix-vector multiply in Value space).
fn vlinear(x: &[Value], w: &Matrix) -> Vec<Value> {
    w.iter()
        .map(|row| {
            row.iter()
                .zip(x.iter())
                .map(|(wi, xi)| vmul(wi, xi))
                .fold(val(0.0), |acc, v| vadd(&acc, &v))
        })
        .collect()
}

/// Softmax over a slice of Values: exp(xi - max) / Σ exp(xj - max).
pub fn vsoftmax(logits: &[Value]) -> Vec<Value> {
    let mx = logits
        .iter()
        .map(|v| v.borrow().data)
        .fold(f32::NEG_INFINITY, f32::max);
    let mx_val = val(mx);
    let exps: Vec<Value> = logits.iter().map(|v| vexp(&vsub(v, &mx_val))).collect();
    let sum = vsum(&exps);
    exps.iter().map(|e| vdiv(e, &sum)).collect()
}

/// RMSNorm: x_i / sqrt(mean(x^2) + eps).  Stabilizes activations.
fn vrmsnorm(x: &[Value]) -> Vec<Value> {
    let n = x.len() as f32;
    let sq_sum = vsum(&x.iter().map(|xi| vmul(xi, xi)).collect::<Vec<_>>());
    let mean_sq = vdiv(&sq_sum, &val(n));
    let eps = val(1e-5);
    let scale = vpow(&vadd(&mean_sq, &eps), -0.5);
    x.iter().map(|xi| vmul(xi, &scale)).collect()
}

/// KV-cache: one growable list of key/value vectors per layer.
pub type KvCache = Vec<Vec<Vec<Value>>>;

/// Allocate empty KV-caches for all layers.
pub fn make_kv_cache(n_layer: usize) -> KvCache {
    vec![Vec::new(); n_layer]
}

/// Run one step of the GPT forward pass for a single token.
///
/// `tok_id` — index into the vocabulary (including BOS).
/// `pos_id` — position within the context window.
/// Returns logits over the full vocabulary.
pub fn gpt(
    tok_id: usize,
    pos_id: usize,
    keys: &mut KvCache,
    vals: &mut KvCache,
    sd: &StateDict,
    cfg: &ModelConfig,
) -> Vec<Value> {
    // 1. Token embedding + positional embedding
    let wte = &sd["wte"][tok_id];
    let wpe = &sd["wpe"][pos_id];
    let mut x: Vec<Value> = wte
        .iter()
        .zip(wpe.iter())
        .map(|(t, p)| vadd(t, p))
        .collect();

    x = vrmsnorm(&x);

    // 2. Transformer layers
    for li in 0..cfg.n_layer {
        // --- Multi-head self-attention with residual ---
        let xr = x.clone(); // save for residual connection
        x = vrmsnorm(&x);

        let q = vlinear(&x, &sd[&format!("layer{}.attn_wq", li)]);
        let k = vlinear(&x, &sd[&format!("layer{}.attn_wk", li)]);
        let v = vlinear(&x, &sd[&format!("layer{}.attn_wv", li)]);

        // Append current K, V to the cache
        keys[li].push(k);
        vals[li].push(v);

        // Split into heads, compute scaled dot-product attention
        let sqrt_hd = (cfg.head_dim as f32).sqrt();
        let mut attn_out: Vec<Value> = Vec::with_capacity(cfg.n_embd);

        for h in 0..cfg.n_head {
            let hs = h * cfg.head_dim;
            let he = hs + cfg.head_dim;
            let q_h: Vec<Value> = q[hs..he].to_vec();

            // Collect cached keys/values for this head
            let k_h: Vec<Vec<Value>> = keys[li].iter().map(|ki| ki[hs..he].to_vec()).collect();
            let v_h: Vec<Vec<Value>> = vals[li].iter().map(|vi| vi[hs..he].to_vec()).collect();

            // Attention weights: softmax(Q·K^T / sqrt(d_head))
            let scores: Vec<Value> = k_h
                .iter()
                .map(|kt| {
                    let dot = vsum(
                        &q_h.iter()
                            .zip(kt.iter())
                            .map(|(qi, ki)| vmul(qi, ki))
                            .collect::<Vec<_>>(),
                    );
                    vdiv(&dot, &val(sqrt_hd))
                })
                .collect();
            let aw = vsoftmax(&scores);

            // Weighted sum of values
            for j in 0..cfg.head_dim {
                let weighted: Vec<Value> = aw
                    .iter()
                    .zip(v_h.iter())
                    .map(|(w, vt)| vmul(w, &vt[j]))
                    .collect();
                attn_out.push(vsum(&weighted));
            }
        }

        // Project back and add residual
        x = vlinear(&attn_out, &sd[&format!("layer{}.attn_wo", li)]);
        x = x.iter().zip(xr.iter()).map(|(a, b)| vadd(a, b)).collect();

        // --- Feed-forward MLP with residual ---
        let xr = x.clone();
        x = vrmsnorm(&x);
        x = vlinear(&x, &sd[&format!("layer{}.mlp_fc1", li)])
            .iter()
            .map(vrelu)
            .collect();
        x = vlinear(&x, &sd[&format!("layer{}.mlp_fc2", li)]);
        x = x.iter().zip(xr.iter()).map(|(a, b)| vadd(a, b)).collect();
    }

    // 3. Output logits
    vlinear(&x, &sd["lm_head"])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(v: &[Value]) -> Vec<f32> {
        v.iter().map(|x| x.borrow().data).collect()
    }

    #[test]
    fn test_softmax_sums_to_one() {
        let logits = vec![val(1.0), val(2.0), val(3.0)];
        let probs = data(&vsoftmax(&logits));
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(probs[0] < probs[1] && probs[1] < probs[2]);
    }

    #[test]
    fn test_softmax_uniform_for_equal_logits() {
        let logits = vec![val(0.5), val(0.5), val(0.5), val(0.5)];
        for p in data(&vsoftmax(&logits)) {
            assert!((p - 0.25).abs() < 1e-6);
        }
    }
}
