# Classic AI: Neural Networks

A backpropagation neural network is a supervised learning model composed of layers of neurons. It processes input signals forward to produce predictions, evaluates the error against expected outputs, and propagates the error backward through the network to update weights via gradient descent.

In this chapter, we build a backpropagation neural network with one hidden layer. This project is ported from the Java `neuralnetworks` codebase. We will learn how to design multidimensional matrix layers in Rust and how to implement JSON serialization for trained networks using `serde`.

The source code for this chapter is in the **neural** crate.


## Crate Dependencies

The **neural** crate depends on `rand` for weight initialization, `serde` for structure mapping, and `serde_json` for file I/O:

```toml
[package]
name = "neural"
version = "0.1.0"
edition = "2021"

[dependencies]
rand = "0.9"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
```


## Structuring the Network with Serde Mapping

We represent the weights using 2D vectors (`Vec<Vec<f64>>`) and keep activation arrays and transient training data. When serializing the network to save its trained state, we only want to store the network size and weights — we should skip the transient activation arrays and training datasets:

```rust
use serde::{Deserialize, Serialize};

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

    // Activation values (transient — not serialized)
    #[serde(skip)]
    inputs: Vec<f64>,
    #[serde(skip)]
    hidden: Vec<f64>,
    #[serde(skip)]
    outputs: Vec<f64>,

    // Training data (transient — not serialized)
    #[serde(skip)]
    input_training: Vec<Vec<f64>>,
    #[serde(skip)]
    output_training: Vec<Vec<f64>>,
    #[serde(skip)]
    current_example: usize,
}
```

### Rust Concept: `#[serde(skip)]`

The `#[serde(skip)]` attribute tells `serde` to ignore these fields when serializing the struct to JSON, and to initialize them with their type's default value (`Default::default()`) when deserializing. This prevents useless data (like temporary activation states) from cluttering our JSON files.


## Implementing the Feedforward and Backpropagation Logic

The network weights are initialized randomly in $[-0.5, 0.5]$. Training runs sequentially through the loaded dataset using online gradient descent:

```rust
use rand::Rng;

impl NeuralNetwork {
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

    pub fn add_training_example(&mut self, inputs: &[f64], outputs: &[f64]) {
        assert_eq!(inputs.len(), self.num_inputs);
        assert_eq!(outputs.len(), self.num_outputs);
        self.input_training.push(inputs.to_vec());
        self.output_training.push(outputs.to_vec());
    }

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

    pub fn recall(&mut self, input: &[f64]) -> Vec<f64> {
        self.inputs = input.to_vec();
        self.forward_pass();
        self.outputs.clone()
    }

    fn forward_pass(&mut self) {
        // Input → Hidden
        for h in 0..self.num_hidden {
            self.hidden[h] = 0.0;
            for i in 0..self.num_inputs {
                self.hidden[h] += self.inputs[i] * self.w1[i][h];
            }
        }

        // Hidden → Output
        for o in 0..self.num_outputs {
            self.outputs[o] = 0.0;
            for h in 0..self.num_hidden {
                self.outputs[o] += sigmoid(self.hidden[h]) * self.w2[h][o];
            }
        }

        // Apply sigmoid activation to output layer
        for o in 0..self.num_outputs {
            self.outputs[o] = sigmoid(self.outputs[o]);
        }
    }

    pub fn train(&mut self) -> f64 {
        if self.input_training.is_empty() {
            return 0.0;
        }

        let example = self.current_example;
        self.current_example = (self.current_example + 1) % self.input_training.len();

        self.inputs = self.input_training[example].clone();
        let expected = self.output_training[example].clone();

        self.forward_pass();

        // Output error delta: (target - output) * sigmoid_derivative
        let mut output_errors = vec![0.0; self.num_outputs];
        for o in 0..self.num_outputs {
            output_errors[o] =
                (expected[o] - self.outputs[o]) * self.outputs[o] * (1.0 - self.outputs[o]);
        }

        // Backpropagate error to hidden layer
        let mut hidden_errors = vec![0.0; self.num_hidden];
        for h in 0..self.num_hidden {
            let sh = sigmoid(self.hidden[h]);
            for o in 0..self.num_outputs {
                hidden_errors[h] += output_errors[o] * self.w2[h][o];
            }
            hidden_errors[h] *= sh * (1.0 - sh);
        }

        // Update hidden → output weights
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

        // Return absolute error sum
        let mut error = 0.0;
        for o in 0..self.num_outputs {
            error += (expected[o] - self.outputs[o]).abs();
        }
        error
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
```


## Saving and Loading Networks

To persist our trained network, we write simple JSON helper methods:

```rust
impl NeuralNetwork {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let mut nn: Self = serde_json::from_str(json)?;
        // Reinitialize the transient skipped activation layers
        nn.inputs = vec![0.0; nn.num_inputs];
        nn.hidden = vec![0.0; nn.num_hidden];
        nn.outputs = vec![0.0; nn.num_outputs];
        Ok(nn)
    }
}
```


## Running the Example

The example program (`examples/example.rs`) trains the network on the classic non-linear XOR gate problem and the linear AND gate, then serializes the result:

```rust
use neural::NeuralNetwork;

fn main() {
    println!("=== XOR Neural Network ===\n");

    let mut nn = NeuralNetwork::new(2, 12, 1);
    nn.learning_rate = 0.8;

    nn.add_training_example(&[0.0, 0.0], &[0.0]);
    nn.add_training_example(&[1.0, 0.0], &[1.0]);
    nn.add_training_example(&[0.0, 1.0], &[1.0]);
    nn.add_training_example(&[1.0, 1.0], &[0.0]);

    for epoch in 0..50000 {
        let error = nn.train();
        if (epoch + 1) % 10000 == 0 {
            println!("  Epoch {:>5}: error = {:.4}", epoch + 1, error);
        }
    }

    println!("\nResults:");
    let inputs = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    for inp in &inputs {
        let out = nn.recall(inp)[0];
        println!("  {} XOR {} = {:.3}", inp[0], inp[1], out);
    }

    // === Serialize ===
    let json = nn.to_json().unwrap();
    println!("\nSerialized Network JSON ({} characters)", json.len());
}
```

Run it using Cargo:

```bash
$ cargo run --example example -p neural
=== XOR Neural Network ===

Training XOR (2 inputs, 12 hidden, 1 output)...
  Epoch 10000: error = 0.0465
  Epoch 20000: error = 0.0152
  Epoch 30000: error = 0.0091
  Epoch 40000: error = 0.0065
  Epoch 50000: error = 0.0051

Results:
  0 XOR 0 = 0.002
  1 XOR 0 = 0.997
  0 XOR 1 = 0.997
  1 XOR 1 = 0.003

Serialized Network JSON (1095 characters)
```


## Wrap-up

The **neural** crate demonstrates:

- Implementing backpropagation arithmetic using 2D matrix vectors.
- Controlling serialization scopes using `#[serde(skip)]` to omit temporary state data.
- Re-initializing dynamic properties post-deserialization.

Next, we look at statistics and probability reasoning using Bayesian classifiers.
