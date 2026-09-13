//! microGPT — Karpathy's minimal GPT in Rust.
//!
//! A dependency-free (aside from `rand`) character-level GPT with scalar
//! autograd.  Trains on `names.txt` and generates new names.
//!
//! # Modules
//! - [`value`] — scalar autograd engine (Value, backward)
//! - [`model`] — weight initialization and state dict
//! - [`gpt`]   — transformer forward pass
//! - [`train`] — training loop with Adam optimizer
//! - [`infer`] — temperature-scaled text generation

pub mod gpt;
pub mod infer;
pub mod model;
pub mod train;
pub mod value;
