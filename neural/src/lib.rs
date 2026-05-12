//! # neural
//!
//! A backpropagation neural network with one hidden layer,
//! ported from Java `neuralnetworks/Neural_1H`.
//!
//! ## Rust Concepts Covered
//!
//! - **2D vectors**: `Vec<Vec<f64>>` for weight matrices
//! - **`serde` serialization**: Save/load trained networks to JSON
//! - **`f64` math**: Sigmoid, derivatives, matrix operations
//! - **`rand` crate**: Weight initialization
//! - **Structs with methods**: Network architecture and training
//! - **Error handling**: `Result` for serialization I/O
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
///    (W1)          (W2)
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralNetwork {
    num_inputs: usize,
    num_hidden: usize,
    num_outputs: usize,

    /// Input-to-hidden weight matrix [num_inputs][num_hidden]
    w1: Vec<Vec<f64>>,
    /// Hidden-to-output weight matrix [num_hidden][num_outputs]
    w2: Vec<Vec<f64>>,

    /// Learning rate for gradient descent
    pub learning_rate: f64,

    // Activation values (not serialized)
    #[serde(skip)]
    inputs: Vec<f64>,
    #[serde(skip)]
    hidden: Vec<f64>,
    #[serde(skip)]
    outputs: Vec<f64>,

    // Training data (not serialized — transient)
    #[serde(skip)]
    input_training: Vec<Vec<f64>>,
    #[serde(skip)]
    output_training: Vec<Vec<f64>>,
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
            w2: vec![vec![0.0; num_outputs]; num_hidden],
            learning_rate: 0.5,
            inputs: vec![0.0; num_inputs],
            hidden: vec![0.0; num_hidden],
            outputs: vec![0.0; num_outputs],
            input_training: Vec::new(),
            output_training: Vec::new(),
            current_example: 0,
        };
        nn.randomize_weights();
        nn
    }

    /// Add a training example (input → expected output).
    pub fn add_training_example(&mut self, inputs: &[f64], outputs: &[f64]) {
        assert_eq!(inputs.len(), self.num_inputs, "Input size mismatch");
        assert_eq!(outputs.len(), self.num_outputs, "Output size mismatch");
        self.input_training.push(inputs.to_vec());
        self.output_training.push(outputs.to_vec());
    }

    /// Randomize all weights to values in [-0.5, 0.5].
    pub fn randomize_weights(&mut self) {
        let mut rng = rand::rng();
        for i in 0..self.num_inputs {
            for h in 0..self.num_hidden {
                self.w1[i][h] = rng.random::<f64>() - 0.5;
            }
        }
        for h in 0..self.num_hidden {
            for o in 0..self.num_outputs {
                self.w2[h][o] = rng.random::<f64>() - 0.5;
            }
        }
    }

    /// Run the network forward on the given inputs.
    ///
    /// Returns the output layer values.
    pub fn recall(&mut self, input: &[f64]) -> Vec<f64> {
        assert_eq!(input.len(), self.num_inputs);
        self.inputs = input.to_vec();
        self.forward_pass();
        self.outputs.clone()
    }

    /// Perform a forward pass through the network.
    fn forward_pass(&mut self) {
        // Input → Hidden
        for h in 0..self.num_hidden {
            self.hidden[h] = 0.0;
            for i in 0..self.num_inputs {
                self.hidden[h] += self.inputs[i] * self.w1[i][h];
            }
        }

        // Hidden → Output (apply sigmoid to hidden activations)
        for o in 0..self.num_outputs {
            self.outputs[o] = 0.0;
            for h in 0..self.num_hidden {
                self.outputs[o] += sigmoid(self.hidden[h]) * self.w2[h][o];
            }
        }

        // Apply sigmoid to outputs
        for o in 0..self.num_outputs {
            self.outputs[o] = sigmoid(self.outputs[o]);
        }
    }

    /// Train on one example (online learning).
    ///
    /// Cycles through training examples in order.
    /// Returns the total absolute error for this example.
    pub fn train(&mut self) -> f64 {
        if self.input_training.is_empty() {
            return 0.0;
        }

        let example = self.current_example;
        self.current_example = (self.current_example + 1) % self.input_training.len();

        // Set inputs
        self.inputs = self.input_training[example].clone();
        let expected = self.output_training[example].clone();

        // Forward pass
        self.forward_pass();

        // Calculate output errors
        // Note: outputs[o] is already post-sigmoid from forward_pass,
        // so the derivative is output*(1-output) directly
        let mut output_errors = vec![0.0; self.num_outputs];
        for o in 0..self.num_outputs {
            output_errors[o] =
                (expected[o] - self.outputs[o]) * self.outputs[o] * (1.0 - self.outputs[o]);
        }

        // Calculate hidden errors (backpropagate)
        // hidden[h] is pre-sigmoid, so we apply sigmoid for the derivative
        let mut hidden_errors = vec![0.0; self.num_hidden];
        for h in 0..self.num_hidden {
            let sh = sigmoid(self.hidden[h]);
            for o in 0..self.num_outputs {
                hidden_errors[h] += output_errors[o] * self.w2[h][o];
            }
            hidden_errors[h] *= sh * (1.0 - sh);
        }

        // Update hidden → output weights (use sigmoid of hidden activation)
        for o in 0..self.num_outputs {
            for h in 0..self.num_hidden {
                self.w2[h][o] += self.learning_rate * output_errors[o] * sigmoid(self.hidden[h]);
            }
        }

        // Update input → hidden weights
        for h in 0..self.num_hidden {
            for i in 0..self.num_inputs {
                self.w1[i][h] += self.learning_rate * hidden_errors[h] * self.inputs[i];
            }
        }

        // Calculate total error
        let mut error = 0.0;
        for o in 0..self.num_outputs {
            error += (expected[o] - self.outputs[o]).abs();
        }
        error
    }

    /// Save the trained network to a JSON string.
    ///
    /// # Rust Concept: `serde_json`
    ///
    /// Serialization converts in-memory structs to data formats.
    /// With `serde`, you just `#[derive(Serialize)]` and call
    /// `serde_json::to_string()`.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Load a network from a JSON string.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let mut nn: Self = serde_json::from_str(json)?;
        // Reinitialize transient fields
        nn.inputs = vec![0.0; nn.num_inputs];
        nn.hidden = vec![0.0; nn.num_hidden];
        nn.outputs = vec![0.0; nn.num_outputs];
        Ok(nn)
    }
}

// ---------------------------------------------------------------------------
// Activation functions
// ---------------------------------------------------------------------------

/// Sigmoid activation function: 1 / (1 + e^(-x))
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Derivative of sigmoid: σ(x) * (1 - σ(x))
///
/// Note: In the backprop implementation, we compute derivatives inline
/// to correctly distinguish pre- vs post-sigmoid values.
#[allow(dead_code)]
fn sigmoid_prime(x: f64) -> f64 {
    let s = sigmoid(x);
    s * (1.0 - s)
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
        let mut nn = NeuralNetwork::new(2, 4, 1);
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

        let nn2 = NeuralNetwork::from_json(&json).unwrap();
        assert_eq!(nn2.num_inputs, 2);
        assert_eq!(nn2.num_hidden, 4);
        assert_eq!(nn2.num_outputs, 1);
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
