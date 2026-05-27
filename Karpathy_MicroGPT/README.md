# microGPT — Karpathy's Minimal GPT in Rust

A compact, dependency-free\* character-level GPT with **scalar autograd**, ported from
[Andrej Karpathy's microGPT](https://github.com/karpathy/nn-zero-to-hero) via the
[Common Lisp version](../loving-common-lisp/src/Karpathy_MicroGPT/).

\*Only external dependency is the `rand` crate for random number generation.

---

## What It Does

1. **Loads** a text corpus (`names.txt` — 32 000 first names, one per line).
2. **Builds** a character-level vocabulary and a tiny GPT model (~4 500 parameters).
3. **Trains** for 1 000 steps using cross-entropy loss and an Adam optimizer with linear LR decay.
4. **Generates** 20 new "hallucinated" names by sampling from the learned distribution.

---

## Architecture

```
Token ID ──► wte (vocab × embd)  ─┐
                                   ├─► + ──► RMSNorm ──┐
Position ID ► wpe (block × embd) ─┘                    │
                                                        ▼
                                              ┌─── Transformer Block ───┐
                                              │  RMSNorm                │
                                              │  Multi-Head Attention   │
                                              │    (Q, K, V projections │
                                              │     + KV cache)         │
                                              │  Residual add           │
                                              │  RMSNorm                │
                                              │  MLP (fc1 → ReLU → fc2)│
                                              │  Residual add           │
                                              └─────────────────────────┘
                                                        │
                                                        ▼
                                              lm_head (vocab × embd)
                                                        │
                                                        ▼
                                                     Logits
```

**Default hyperparameters** (matching the Lisp source):

| Parameter | Value |
|-----------|-------|
| `n_layer` | 1 |
| `n_embd` | 16 |
| `block_size` | 16 |
| `n_head` | 4 |
| `head_dim` | 4 |

---

## Source Layout

```
Karpathy_MicroGPT/
├── Cargo.toml          # Crate manifest
├── names.txt           # Training corpus (32k names)
├── README.md
└── src/
    ├── lib.rs           # Module declarations
    ├── main.rs          # Entry point: data → train → generate
    ├── value.rs         # Scalar autograd engine (Value, backward)
    ├── model.rs         # Weight initialization & state dict
    ├── gpt.rs           # Transformer forward pass
    ├── train.rs         # Training loop with Adam optimizer
    └── infer.rs         # Temperature-scaled text generation
```

### Module Responsibilities

| Module | Purpose |
|--------|---------|
| **`value`** | `Value` type wrapping `f32` with grad tracking. Differentiable ops (`vadd`, `vmul`, `vpow`, `vlog`, `vexp`, `vrelu`) and reverse-mode `backward()`. |
| **`model`** | `ModelConfig` struct, Gaussian weight init, `StateDict` (HashMap of named weight matrices), flat `params` Vec for optimizer. |
| **`gpt`** | `gpt()` forward pass: embedding lookup → RMSNorm → multi-head self-attention with KV-cache → residual → MLP → logits. |
| **`train`** | `run_training()`: tokenizes docs, runs forward pass, computes cross-entropy loss, backpropagates, applies Adam with bias correction and linear LR decay. |
| **`infer`** | `run_inference()`: autoregressive sampling with temperature=0.5, stops on BOS (end-of-sequence). |

---

## Key Concepts

### Scalar Autograd

Every floating-point value in the network is wrapped in a `Value` (`Rc<RefCell<ValueInner>>`) that records:

- **`data`** — the numeric value.
- **`grad`** — accumulated gradient (filled by `backward()`).
- **`children`** — parent nodes in the computational graph.
- **`local_grads`** — ∂(self)/∂(child) at forward-pass values.

Calling `backward(&loss)` topologically sorts the graph and propagates gradients from the loss to every parameter.

### Adam Optimizer

The training loop implements a full Adam optimizer:
- Bias-corrected first moment (mean of gradients)
- Bias-corrected second moment (mean of squared gradients)
- Linear learning rate decay from `lr` down to 0 over the training run

---

## How to Run

```bash
# From the workspace root:
cargo run -p microgpt --release

# Or from this directory:
cargo run --release
```

**Note:** `names.txt` must be in the current working directory.

### Expected Output

```
num docs: 32032
vocab size: 28
num params: 4540
step    1/1000 | loss 3.3217
step    2/1000 | loss 3.2866
...
step 1000/1000 | loss 2.1043

--- inference (new, hallucinated names) ---
sample  1: kariel
sample  2: jenna
sample  3: alden
...
```

---

## Rust Concepts Demonstrated

| Concept | Where Used |
|---------|-----------|
| `Rc<RefCell<T>>` interior mutability | `value.rs` — shared mutable autograd nodes |
| Reverse-mode autodiff | `value.rs` — `backward()` with topological sort |
| `HashMap` state dict | `model.rs` — named weight matrices |
| Iterators & combinators | Throughout — `map`, `zip`, `fold`, `collect` |
| `BTreeSet` for sorted vocab | `main.rs` — deterministic character ordering |
| `rand` crate | `model.rs` (Gaussian init), `infer.rs` (sampling) |
| Module organization | `lib.rs` — clean separation of concerns |

---

## License

Copyright Mark Watson. Apache 2 License.
