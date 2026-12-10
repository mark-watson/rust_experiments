//! # neural
//!
//! A backpropagation neural network with one hidden layer,
//! ported from Java `neuralnetworks/Neural_1H`.
//!
//! ## Rust Concepts Covered
//!
//! - **2D vectors**: `Vec<Vec<f64>>` for weight matrices
//! - **`serde` serialization**: Save/load trained networks to JSON
//! - **`f64` math**: Sigmoid, derivatives, matrix-vector products
//! - **Iterators**: `map`/`sum`/`collect` for the forward and backward passes
//! - **`rand` crate**: Weight initialization
//! - **Structs with methods**: Network architecture and training
//! - **Error handling**: `Result` for JSON serialization
//!
//! ## Example
//!
//! ```rust
//! use neural::NeuralNetwork;
//!
//! // XOR problem
//! let mut nn = NeuralNetwork::new(2, 4, 1);
//! nn.add_training_example(&[0.0, 0.0], &[0.0]);
//! nn.add_training_example(&[1.0, 0.0], &[1.0]);
//! nn.add_training_example(&[0.0, 1.0], &[1.0]);
//! nn.add_training_example(&[1.0, 1.0], &[0.0]);
//!
//! for _ in 0..10000 {
//!     nn.train();
//! }
//!
//! let output = nn.recall(&[1.0, 0.0]);
//! assert!(output[0] > 0.5, "1 XOR 0 should be ~1.0");
//! ```

use rand::Rng;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Neural Network
// ---------------------------------------------------------------------------

/// A backpropagation neural network with one hidden layer.
///
/// # Rust Concept: `serde` derive
///
/// The `#[derive(Serialize, Deserialize)]` attributes automatically
/// generate serialization code. This lets you save/load trained
/// networks without writing custom parsing code.
///
/// # Architecture
///
/// ```text
/// Input Layer → Hidden Layer → Output Layer
///         (w1, b1)       (w2, b2)
/// ```
///
/// Each hidden neuron computes `sigmoid(sum(input[i] * w1[i][h]) + b1[h])`,
/// and each output neuron does the same with `w2` and `b2`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralNetwork {
    num_inputs: usize,
    num_hidden: usize,
    num_outputs: usize,

    /// Input-to-hidden weight matrix `[num_inputs][num_hidden]`
    w1: Vec<Vec<f64>>,
    /// Hidden layer biases `[num_hidden]`
    b1: Vec<f64>,
    /// Hidden-to-output weight matrix `[num_hidden][num_outputs]`
    w2: Vec<Vec<f64>>,
    /// Output layer biases `[num_outputs]`
    b2: Vec<f64>,

    /// Learning rate for gradient descent
    pub learning_rate: f64,

    /// Training data as `(inputs, expected_outputs)` pairs.
    /// Not saved to JSON: a trained network only needs its weights.
    #[serde(skip)]
    training_examples: Vec<(Vec<f64>, Vec<f64>)>,
    /// Index of the next training example `train` will use.
    #[serde(skip)]
    current_example: usize,
}

impl NeuralNetwork {
    /// Create a new neural network with random weights.
    ///
    /// # Arguments
    ///
    /// - `num_inputs`: Number of input neurons
    /// - `num_hidden`: Number of hidden neurons
    /// - `num_outputs`: Number of output neurons
    pub fn new(num_inputs: usize, num_hidden: usize, num_outputs: usize) -> Self {
        let mut nn = Self {
            num_inputs,
            num_hidden,
            num_outputs,
            w1: vec![vec![0.0; num_hidden]; num_inputs],
            b1: vec![0.0; num_hidden],
            w2: vec![vec![0.0; num_outputs]; num_hidden],
            b2: vec![0.0; num_outputs],
            learning_rate: 0.5,
            training_examples: Vec::new(),
            current_example: 0,
        };
        nn.randomize_weights();
        nn
    }

    /// Add a training example (input → expected output).
    ///
    /// # Panics
    ///
    /// Panics if the example dimensions do not match the network.
    pub fn add_training_example(&mut self, inputs: &[f64], outputs: &[f64]) {
        assert_eq!(inputs.len(), self.num_inputs, "Input size mismatch");
        assert_eq!(outputs.len(), self.num_outputs, "Output size mismatch");
        self.training_examples
            .push((inputs.to_vec(), outputs.to_vec()));
    }

    /// Randomize all weights and biases to values in [-0.5, 0.5].
    pub fn randomize_weights(&mut self) {
        let mut rng = rand::rng();
        // `iter_mut().flatten()` visits every element of a `Vec<Vec<f64>>`.
        for w in self.w1.iter_mut().flatten() {
            *w = rng.random::<f64>() - 0.5;
        }
        for w in self.w2.iter_mut().flatten() {
            *w = rng.random::<f64>() - 0.5;
        }
        for b in self.b1.iter_mut().chain(self.b2.iter_mut()) {
            *b = rng.random::<f64>() - 0.5;
        }
    }

    /// Forward pass: compute the hidden and output activations for `input`.
    ///
    /// Both returned vectors hold values *after* the sigmoid, in (0, 1).
    /// `train` needs the hidden activations too, which is why this returns
    /// both layers.
    fn forward(&self, input: &[f64]) -> (Vec<f64>, Vec<f64>) {
        // Input → Hidden
        let hidden: Vec<f64> = (0..self.num_hidden)
            .map(|h| {
                let sum: f64 = (0..self.num_inputs).map(|i| input[i] * self.w1[i][h]).sum();
                sigmoid(sum + self.b1[h])
            })
            .collect();

        // Hidden → Output
        let outputs: Vec<f64> = (0..self.num_outputs)
            .map(|o| {
                let sum: f64 = (0..self.num_hidden)
                    .map(|h| hidden[h] * self.w2[h][o])
                    .sum();
                sigmoid(sum + self.b2[o])
            })
            .collect();

        (hidden, outputs)
    }

    /// Run the network on `input` and return the output layer values.
    ///
    /// # Panics
    ///
    /// Panics if the input length does not match the network.
    pub fn predict(&self, input: &[f64]) -> Vec<f64> {
        assert_eq!(input.len(), self.num_inputs, "Input size mismatch");
        let (_hidden, outputs) = self.forward(input);
        outputs
    }

    /// Same as [`NeuralNetwork::predict`]; "recall" is the name used in the
    /// original Java code.
    pub fn recall(&self, input: &[f64]) -> Vec<f64> {
        self.predict(input)
    }

    /// Train on one example (online learning) and return its total absolute
    /// error *before* the weights were updated.
    ///
    /// Each call uses the next training example, cycling back to the first
    /// after the last one. So with 4 examples, 4 calls make one *epoch*.
    // Index loops (`w2[h][o]`) mirror the math more clearly than iterator
    // chains here, so we silence Clippy's suggestion to use iterators.
    #[allow(clippy::needless_range_loop)]
    pub fn train(&mut self) -> f64 {
        if self.training_examples.is_empty() {
            return 0.0;
        }

        let example = self.current_example;
        self.current_example = (self.current_example + 1) % self.training_examples.len();
        // Clone so we don't hold a borrow of `self` while updating weights.
        let (input, expected) = self.training_examples[example].clone();

        // 1. Forward pass
        let (hidden, outputs) = self.forward(&input);

        // 2. Output deltas: error × sigmoid derivative.
        //    For a sigmoid output y, the derivative is y * (1 - y).
        let output_deltas: Vec<f64> = (0..self.num_outputs)
            .map(|o| (expected[o] - outputs[o]) * outputs[o] * (1.0 - outputs[o]))
            .collect();

        // 3. Hidden deltas: send output deltas backwards through w2
        //    ("backpropagation"), times the hidden sigmoid derivative.
        let hidden_deltas: Vec<f64> = (0..self.num_hidden)
            .map(|h| {
                let back: f64 = (0..self.num_outputs)
                    .map(|o| output_deltas[o] * self.w2[h][o])
                    .sum();
                back * hidden[h] * (1.0 - hidden[h])
            })
            .collect();

        // 4. Gradient descent: nudge every weight and bias in the direction
        //    that reduces the error.
        for o in 0..self.num_outputs {
            for h in 0..self.num_hidden {
                self.w2[h][o] += self.learning_rate * output_deltas[o] * hidden[h];
            }
            self.b2[o] += self.learning_rate * output_deltas[o];
        }
        for h in 0..self.num_hidden {
            for i in 0..self.num_inputs {
                self.w1[i][h] += self.learning_rate * hidden_deltas[h] * input[i];
            }
            self.b1[h] += self.learning_rate * hidden_deltas[h];
        }

        // Total absolute error for this example.
        expected
            .iter()
            .zip(&outputs)
            .map(|(e, o)| (e - o).abs())
            .sum()
    }

    /// Save the trained network (sizes, weights, biases, learning rate)
    /// to a JSON string.
    ///
    /// # Rust Concept: `serde_json`
    ///
    /// Serialization converts in-memory structs to data formats.
    /// With `serde`, you just `#[derive(Serialize)]` and call
    /// `serde_json::to_string()`.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Load a network from a JSON string created by [`NeuralNetwork::to_json`].
    ///
    /// The `#[serde(skip)]` training fields start out empty.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }
}

// ---------------------------------------------------------------------------
// Activation function
// ---------------------------------------------------------------------------

/// Sigmoid activation function: 1 / (1 + e^(-x)), squashes any number
/// into the range (0, 1).
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sigmoid() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-10);
        assert!(sigmoid(10.0) > 0.99);
        assert!(sigmoid(-10.0) < 0.01);
    }

    #[test]
    fn test_network_creation() {
        let nn = NeuralNetwork::new(2, 4, 1);
        assert_eq!(nn.w1.len(), 2);
        assert_eq!(nn.w1[0].len(), 4);
        assert_eq!(nn.w2.len(), 4);
        assert_eq!(nn.w2[0].len(), 1);
    }

    #[test]
    fn test_recall() {
        let nn = NeuralNetwork::new(2, 4, 1);
        let output = nn.recall(&[0.5, 0.5]);
        assert_eq!(output.len(), 1);
        assert!(output[0] >= 0.0 && output[0] <= 1.0);
    }

    #[test]
    fn test_xor_training() {
        let mut nn = NeuralNetwork::new(2, 12, 1);
        nn.learning_rate = 0.8;

        // XOR training data
        nn.add_training_example(&[0.0, 0.0], &[0.0]);
        nn.add_training_example(&[1.0, 0.0], &[1.0]);
        nn.add_training_example(&[0.0, 1.0], &[1.0]);
        nn.add_training_example(&[1.0, 1.0], &[0.0]);

        // Train for many iterations (online training needs many passes)
        for _ in 0..50000 {
            nn.train();
        }

        // Test XOR outputs (with relaxed thresholds for robustness)
        let out_00 = nn.recall(&[0.0, 0.0])[0];
        let out_10 = nn.recall(&[1.0, 0.0])[0];
        let out_01 = nn.recall(&[0.0, 1.0])[0];
        let out_11 = nn.recall(&[1.0, 1.0])[0];

        assert!(out_00 < 0.3, "0 XOR 0 should be ~0: {out_00}");
        assert!(out_10 > 0.7, "1 XOR 0 should be ~1: {out_10}");
        assert!(out_01 > 0.7, "0 XOR 1 should be ~1: {out_01}");
        assert!(out_11 < 0.3, "1 XOR 1 should be ~0: {out_11}");
    }

    #[test]
    fn test_serialization() {
        let nn = NeuralNetwork::new(2, 4, 1);
        let json = nn.to_json().unwrap();
        assert!(json.contains("num_inputs"));
        assert!(json.contains("w1"));
        assert!(json.contains("b1"));

        let nn2 = NeuralNetwork::from_json(&json).unwrap();
        assert_eq!(nn2.num_inputs, 2);
        assert_eq!(nn2.num_hidden, 4);
        assert_eq!(nn2.num_outputs, 1);
    }

    #[test]
    fn test_training_reduces_error() {
        let mut nn = NeuralNetwork::new(2, 4, 1);
        nn.add_training_example(&[1.0, 0.0], &[1.0]);
        let first_error = nn.train();
        for _ in 0..1000 {
            nn.train();
        }
        assert!(nn.train() < first_error);
    }

    #[test]
    fn test_train_without_examples() {
        let mut nn = NeuralNetwork::new(2, 4, 1);
        assert_eq!(nn.train(), 0.0);
    }

    #[test]
    fn test_serialized_network_recalls() {
        let nn = NeuralNetwork::new(2, 4, 1);
        let before = nn.recall(&[0.5, 0.25]);
        let json = nn.to_json().unwrap();
        let nn2 = NeuralNetwork::from_json(&json).unwrap();
        let after = nn2.recall(&[0.5, 0.25]);
        assert_eq!(before.len(), after.len());
        for (x, y) in before.iter().zip(after.iter()) {
            assert!((x - y).abs() < 1e-12, "{x} vs {y}");
        }
    }

    #[test]
    fn test_and_gate() {
        let mut nn = NeuralNetwork::new(2, 8, 1);
        nn.learning_rate = 0.8;

        nn.add_training_example(&[0.0, 0.0], &[0.0]);
        nn.add_training_example(&[1.0, 0.0], &[0.0]);
        nn.add_training_example(&[0.0, 1.0], &[0.0]);
        nn.add_training_example(&[1.0, 1.0], &[1.0]);

        for _ in 0..30000 {
            nn.train();
        }

        let out_11 = nn.recall(&[1.0, 1.0])[0];
        let out_00 = nn.recall(&[0.0, 0.0])[0];
        assert!(out_11 > 0.7, "1 AND 1 should be ~1: {out_11}");
        assert!(out_00 < 0.3, "0 AND 0 should be ~0: {out_00}");
    }
}
