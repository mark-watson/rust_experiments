# Classic AI: Neural Networks

In 1986, David Rumelhart, Geoffrey Hinton, and Ronald Williams published a landmark paper that changed AI history: "Learning Representations by Back-Propagating Errors." The backpropagation algorithm had been discovered and rediscovered several times before, but this paper's clear formulation and experimental demonstrations — including teaching a network to learn internal representations for XOR — triggered the first neural network renaissance. Every deep learning system in use today, from image classifiers to large language models, uses a scaled-up version of the algorithm described in that paper.

A backpropagation neural network is a **supervised learning** model. It learns by example: you show it many (input, expected-output) pairs, and it adjusts its internal parameters — the weights on connections between neurons — to minimize the difference between its predictions and the correct answers. The adjustment rule is gradient descent: compute how much each weight contributed to the error, then nudge the weight in the direction that reduces the error. The word "backpropagation" refers to the efficient way the error signal is propagated backwards through the layers using the chain rule of calculus.

Networks with one hidden layer — like the one in this chapter — are **universal function approximators**: given enough neurons, they can learn to approximate any continuous function. This theoretical guarantee is what makes them so broadly useful. In practice, the XOR function is the classic benchmark for demonstrating that a network can learn a non-linear input-output relationship — something that a linear model (single-layer perceptron) cannot do. If a network can learn XOR, it has the representational power needed for real tasks.

In this chapter we build a backpropagation neural network from scratch in Rust. We will learn how to design layered matrix computations, implement gradient descent, and serialize trained networks to JSON using `serde`.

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

The network has three layers: input, hidden, and output. It stores two weight matrices: one connecting inputs to hidden neurons (`w1`), and one connecting hidden neurons to output neurons (`w2`). During training and inference, we also need activation arrays to hold the current values at each layer.

A critical serialization requirement: we want to save trained networks to disk so they can be loaded and used later without retraining. But we should only serialize the weights — the activation arrays and training data are transient state that can be reconstructed from the network dimensions. The `#[serde(skip)]` attribute handles this:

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

    pub learning_rate: f64,

    // Activation values — not serialized (transient per-call state)
    #[serde(skip)]
    inputs: Vec<f64>,
    #[serde(skip)]
    hidden: Vec<f64>,
    #[serde(skip)]
    outputs: Vec<f64>,

    // Training data — not serialized (caller provides on each run)
    #[serde(skip)]
    input_training: Vec<Vec<f64>>,
    #[serde(skip)]
    output_training: Vec<Vec<f64>>,
    #[serde(skip)]
    current_example: usize,
}
```

### Rust Concept: `#[serde(skip)]`

The `#[serde(skip)]` attribute instructs `serde` to:

1. **Skip the field when serializing** — it will not appear in the JSON output.
2. **Initialize the field with `Default::default()` when deserializing** — a `Vec<f64>` will be initialized as an empty vector.

The result is a clean separation between the network's *persistent state* (dimensions and weights, which are serialized) and its *working state* (activation buffers and training data, which are ephemeral). The JSON representation of a trained network contains exactly what is needed to reconstruct it for inference — nothing more.

The weight matrices `w1` and `w2` use `Vec<Vec<f64>>` — a vector of vectors, representing a 2D matrix in row-major form. `w1[i][h]` is the weight from input neuron `i` to hidden neuron `h`. `w2[h][o]` is the weight from hidden neuron `h` to output neuron `o`. This representation is not as memory-efficient as a flat array with manual indexing, but it is clear and idiomatic for a pedagogical implementation.


## Implementing the Feedforward and Backpropagation Logic

### Initialization

Weights are initialized randomly in the interval $[-0.5, 0.5]$. Random initialization is essential — if all weights started at zero, every neuron in the hidden layer would compute the same value and receive the same gradient update, and the network would never learn any useful internal representations. The random asymmetry lets different neurons specialize for different features:

```rust
impl NeuralNetwork {
    pub fn new(num_inputs: usize, num_hidden: usize, num_outputs: usize) -> Self {
        let mut nn = Self {
            num_inputs, num_hidden, num_outputs,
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
```

### The Forward Pass

The forward pass computes the network's prediction for a given input. It flows in two matrix-vector products: input → hidden, then hidden → output. The sigmoid activation function $\sigma(x) = \frac{1}{1 + e^{-x}}$ is applied at each stage to introduce non-linearity:

```rust
    fn forward_pass(&mut self) {
        // Input → Hidden: sum weighted inputs
        for h in 0..self.num_hidden {
            self.hidden[h] = 0.0;
            for i in 0..self.num_inputs {
                self.hidden[h] += self.inputs[i] * self.w1[i][h];
            }
        }

        // Hidden → Output: apply sigmoid to hidden activations, then sum
        for o in 0..self.num_outputs {
            self.outputs[o] = 0.0;
            for h in 0..self.num_hidden {
                self.outputs[o] += sigmoid(self.hidden[h]) * self.w2[h][o];
            }
        }

        // Apply sigmoid to output layer
        for o in 0..self.num_outputs {
            self.outputs[o] = sigmoid(self.outputs[o]);
        }
    }
```

The sigmoid function squashes any real number into the range $(0, 1)$, which has two consequences. First, it provides a smooth non-linearity that the gradient can flow through during backpropagation. Second, output values in $(0, 1)$ are naturally interpreted as probabilities, making sigmoid appropriate for binary classification problems like XOR.

```rust
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
```

The derivative of sigmoid, which we need for backpropagation, is elegantly self-referential: $\sigma'(x) = \sigma(x)(1 - \sigma(x))$. If you have already computed the sigmoid output, you can compute its derivative for free. This is why we see `self.outputs[o] * (1.0 - self.outputs[o])` in the training code.

### The Backward Pass (Backpropagation)

Training one example works in three phases: forward pass to get predictions, error computation to measure the mistake, and weight update to reduce the mistake:

```rust
    pub fn train(&mut self) -> f64 {
        if self.input_training.is_empty() {
            return 0.0;
        }

        let example = self.current_example;
        self.current_example = (self.current_example + 1) % self.input_training.len();

        self.inputs = self.input_training[example].clone();
        let expected = self.output_training[example].clone();

        self.forward_pass();

        // Compute output error deltas: (target - output) * sigmoid_derivative
        // This is the gradient of the loss with respect to the pre-activation output
        let mut output_errors = vec![0.0; self.num_outputs];
        for o in 0..self.num_outputs {
            output_errors[o] =
                (expected[o] - self.outputs[o]) * self.outputs[o] * (1.0 - self.outputs[o]);
        }

        // Backpropagate error through the hidden layer using the chain rule
        let mut hidden_errors = vec![0.0; self.num_hidden];
        for h in 0..self.num_hidden {
            let sh = sigmoid(self.hidden[h]);
            for o in 0..self.num_outputs {
                hidden_errors[h] += output_errors[o] * self.w2[h][o];
            }
            hidden_errors[h] *= sh * (1.0 - sh);
        }

        // Update hidden → output weights (gradient descent step)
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

        // Return absolute error for monitoring
        let mut error = 0.0;
        for o in 0..self.num_outputs {
            error += (expected[o] - self.outputs[o]).abs();
        }
        error
    }
```

The weight update rule is the core of gradient descent. For a weight $w$ connecting neuron $j$ to neuron $k$, the update is:

$$w \mathrel{+}= \text{learning\_rate} \times \delta_k \times a_j$$

Where $\delta_k$ is the error delta for neuron $k$ and $a_j$ is the activation of the feeding neuron $j$. The error delta at the output layer is `(expected - output) * sigmoid_derivative`. At the hidden layer, it is the weighted sum of the output deltas that neuron feeds into, scaled by the hidden neuron's own sigmoid derivative. This cascade — from output backwards to input — is the "back" in backpropagation.

The `current_example` index cycles through the training data sequentially, implementing **online gradient descent** (one example per weight update). For small datasets like XOR (four examples), this converges well. For larger datasets, mini-batch gradient descent — averaging gradients over a small batch of examples — provides better stability.


## Saving and Loading Networks

```rust
impl NeuralNetwork {
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let mut nn: Self = serde_json::from_str(json)?;
        // Reinitialize the skipped activation arrays to the correct dimensions
        nn.inputs = vec![0.0; nn.num_inputs];
        nn.hidden = vec![0.0; nn.num_hidden];
        nn.outputs = vec![0.0; nn.num_outputs];
        Ok(nn)
    }
}
```

After deserializing from JSON, the `#[serde(skip)]` fields contain empty vectors (their `Default` values). We reinitialize them from the serialized dimension fields (`num_inputs`, `num_hidden`, `num_outputs`). This is the post-deserialization repair step — a common pattern when some fields depend on values in other fields.


## Running the Example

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

    let json = nn.to_json().unwrap();
    println!("\nSerialized Network JSON ({} characters)", json.len());
}
```

Run it using Cargo:

```bash
$ cargo run --example example -p neural
=== XOR Neural Network ===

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

The network achieves near-perfect XOR outputs: inputs that should produce 1.0 produce 0.997; inputs that should produce 0.0 produce 0.002. The error steadily decreasing over epochs confirms that gradient descent is working — the network is genuinely learning, not memorizing by luck. Why 12 hidden neurons? Empirically, 12 provides enough capacity to learn XOR quickly while remaining small enough to see clear convergence behavior.


## Wrap-up

You just implemented, from scratch, the algorithm that launched the modern AI era. The backpropagation network in this chapter uses the same fundamental mathematics as the multi-billion-parameter models behind today's AI assistants — forward pass through weighted linear combinations and sigmoid activations, backward pass using the chain rule to compute gradients, gradient descent to update weights. The only differences are scale (12 hidden neurons vs. hundreds of billions of parameters), architecture (one hidden layer vs. dozens of transformer blocks), and activation function (sigmoid vs. ReLU and its variants).

The Rust implementation demonstrates a key pattern that recurs throughout systems programming: mutable borrowed state (`&mut self`) for in-place computation, `#[serde(skip)]` for clean separation of persistent and transient data, and `Vec<Vec<f64>>` as a readable if not maximally performant matrix representation. For production-scale neural networks in Rust, look at the [candle](https://github.com/huggingface/candle) library from Hugging Face, which provides GPU-accelerated tensor operations using the same ownership principles.

The next chapter shifts from learning to reasoning: how do we represent and manipulate probability distributions in Rust? Bayesian inference, the mathematical framework that underlies spam filters, medical diagnostics, A/B testing, and probabilistic machine learning, gives us a principled way to update beliefs as evidence arrives — and produces results that are both more interpretable and more robust than neural networks for many small-data problems.
