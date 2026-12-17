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

The network has three layers: input, hidden, and output. It stores two weight matrices: one connecting inputs to hidden neurons (`w1`), and one connecting hidden neurons to output neurons (`w2`). Each hidden and output neuron also has a **bias** (`b1` and `b2`): a learned number added to the neuron's weighted sum. Without a bias, a neuron whose inputs are all zero always produces `sigmoid(0) = 0.5`, no matter what the weights are. The bias lets each neuron shift its threshold, which is especially important for XOR, where the input `[0, 0]` must produce 0.

A critical serialization requirement: we want to save trained networks to disk so they can be loaded and used later without retraining. We serialize the sizes, weights, biases, and learning rate. The training data is transient state that does not belong in the saved model. The `#[serde(skip)]` attribute handles this:

```rust
use serde::{Deserialize, Serialize};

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
```

### Rust Concept: `#[serde(skip)]`

The `#[serde(skip)]` attribute instructs `serde` to:

1. **Skip the field when serializing** — it will not appear in the JSON output.
2. **Initialize the field with `Default::default()` when deserializing** — the training-example `Vec<(Vec<f64>, Vec<f64>)>` becomes empty and `current_example` becomes `0`.

The result is a clean separation between the network's serialized state (dimensions, weights, biases, and learning rate) and its working state (training examples and the position in them, which are ephemeral). The JSON representation reconstructs the trained network for inference or further training; it omits only the examples and the cursor into them.

Training examples are stored as a `Vec` of `(inputs, expected_outputs)` tuples, so an input can never get out of step with its expected output. The weight matrices `w1` and `w2` use `Vec<Vec<f64>>` — a vector of vectors, representing a 2D matrix in row-major form. `w1[i][h]` is the weight from input neuron `i` to hidden neuron `h`. `w2[h][o]` is the weight from hidden neuron `h` to output neuron `o`. This representation is not as memory-efficient as a flat array with manual indexing, but it is clear and idiomatic for a pedagogical implementation.


## Implementing the Feedforward and Backpropagation Logic

### Initialization

Weights and biases are initialized randomly in the interval `[-0.5, 0.5]`$. Random initialization is essential — if all weights and biases started identically, every neuron in the hidden layer would compute the same value and receive the same gradient update, and the network would never learn any useful internal representations. The random asymmetry lets different neurons specialize for different features:

```rust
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
```

`iter_mut()` yields a mutable reference to each row of the matrix, and `.flatten()` turns that iterator-of-rows into one iterator over every element, so a single `for` loop visits all of `w1`. `.chain(...)` glues two iterators together end to end, letting one loop fill both bias vectors.

### The Forward Pass

The forward pass computes the network's prediction for a given input. It flows in two matrix-vector products: input → hidden, then hidden → output. Each neuron adds up its weighted inputs, adds its bias, and applies the sigmoid. The sigmoid activation function `\sigma(x) = \frac{1}{1 + e^{-x}}`$ is applied at each stage to introduce non-linearity:

```rust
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
```

`forward` takes `&self` — it only reads the weights — and returns both layers as a tuple `(hidden, outputs)`. The public prediction method just discards the hidden layer with `_hidden`:

```rust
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
```

Because predicting does not modify the network, `predict` (and its alias `recall`, the name used in the original Java code) take `&self`. You can share a trained network between threads or call it from several places at once without any `mut`.

The sigmoid function squashes any real number into the range `(0, 1)`$, which has two consequences. First, it provides a smooth non-linearity that the gradient can flow through during backpropagation. Second, output values in `(0, 1)`$ are naturally interpreted as probabilities, making sigmoid appropriate for binary classification problems like XOR.

```rust
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
```

The derivative of sigmoid, which we need for backpropagation, is elegantly self-referential: `\sigma'(x) = \sigma(x)(1 - \sigma(x))`$. If you have already computed the sigmoid output `y`, its derivative is just `y * (1 - y)`. This is why we see `outputs[o] * (1.0 - outputs[o])` and `hidden[h] * (1.0 - hidden[h])` in the training code: `forward` returns post-sigmoid values, so no extra sigmoid calls are needed.

### The Backward Pass (Backpropagation)

Training one example works in four steps: a forward pass to get predictions, output deltas that measure the mistake, hidden deltas that propagate the mistake backwards, and a gradient-descent update to the weights and biases:

```rust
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
```

Two Rust details are worth pointing out. First, `self.training_examples[example].clone()` copies the example out of `self`. Without the clone, `input` and `expected` would *borrow* from `self`, and the borrow checker would then refuse to let us modify `self.w1` and `self.w2` in step 4, because Rust does not allow mutating a struct while part of it is borrowed. For a handful of numbers the copy is negligible. Second, the `#[allow(clippy::needless_range_loop)]` attribute tells Clippy (Rust's linter) not to suggest replacing the index loops in step 4 with iterator chains: here, `self.w2[h][o]` reads exactly like the math.

The weight update rule is the core of gradient descent. For a weight `w`$ connecting neuron `j`$ to neuron `k`$, the update is:

```$
w \mathrel{+}= \text{learning\_rate} \times \delta_k \times a_j
```

Where `\delta_k`$ is the error delta for neuron `k`$ and `a_j`$ is the activation of the feeding neuron `j`$. A bias works like a weight whose input is always 1, so its update is just `learning_rate * delta`. The error delta at the output layer is `(expected - output) * sigmoid_derivative`. At the hidden layer, it is the weighted sum of the output deltas that neuron feeds into, scaled by the hidden neuron's own sigmoid derivative. This cascade — from output backwards to input — is the "back" in backpropagation.

The `current_example` index cycles through the training data sequentially, implementing **online gradient descent** (one example per weight update). One pass over all the examples is called an **epoch**; with the four XOR examples, four calls to `train` make one epoch. For small datasets like XOR (four examples), this converges well. For larger datasets, mini-batch gradient descent — averaging gradients over a small batch of examples — provides better stability.


## Saving and Loading Networks

```rust
impl NeuralNetwork {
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
```

After deserializing from JSON, the `#[serde(skip)]` fields get their `Default` values: an empty list of training examples and `current_example = 0`. Because the network keeps no other hidden working state, nothing needs repairing after loading — the `?` operator returns any parse error to the caller, and otherwise the loaded network is ready to `predict`.


## Running the Example

```rust
use neural::NeuralNetwork;

fn main() {
    // === XOR Problem ===
    println!("=== XOR Neural Network ===\n");

    let mut nn = NeuralNetwork::new(2, 12, 1);
    nn.learning_rate = 0.8;

    nn.add_training_example(&[0.0, 0.0], &[0.0]);
    nn.add_training_example(&[1.0, 0.0], &[1.0]);
    nn.add_training_example(&[0.0, 1.0], &[1.0]);
    nn.add_training_example(&[1.0, 1.0], &[0.0]);

    println!("Training XOR (2 inputs, 12 hidden, 1 output)...");

    let inputs = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let expected = [0.0, 1.0, 1.0, 0.0];

    // Each `train()` call uses one example; 4 calls = 1 epoch over the data.
    for epoch in 1..=10000 {
        for _ in 0..4 {
            nn.train();
        }
        if epoch % 2000 == 0 {
            // Measure every example with the weights as they stand after
            // this epoch's four updates.
            let epoch_error: f64 = inputs
                .iter()
                .zip(expected.iter())
                .map(|(input, target)| (nn.recall(input)[0] - target).abs())
                .sum();
            println!("  Epoch {epoch:>5}: total error = {epoch_error:.4}");
        }
    }

    println!("\nResults:");
    for (inp, exp) in inputs.iter().zip(expected.iter()) {
        let out = nn.recall(inp)[0];
        println!(
            "  {} XOR {} = {:.3} (expected {:.0})",
            inp[0] as u8, inp[1] as u8, out, exp
        );
    }

    // === AND Gate ===
    println!("\n=== AND Gate ===\n");

    let mut nn = NeuralNetwork::new(2, 8, 1);
    nn.learning_rate = 0.8;

    nn.add_training_example(&[0.0, 0.0], &[0.0]);
    nn.add_training_example(&[1.0, 0.0], &[0.0]);
    nn.add_training_example(&[0.0, 1.0], &[0.0]);
    nn.add_training_example(&[1.0, 1.0], &[1.0]);

    println!("Training AND gate...");
    for _ in 0..(4 * 5000) {
        nn.train();
    }

    println!("\nResults:");
    for inp in &inputs {
        let out = nn.recall(inp)[0];
        let exp = if inp[0] > 0.5 && inp[1] > 0.5 {
            1.0
        } else {
            0.0
        };
        println!(
            "  {} AND {} = {:.3} (expected {:.0})",
            inp[0] as u8, inp[1] as u8, out, exp
        );
    }

    // === JSON serialization ===
    println!("\n=== JSON Serialization ===\n");
    let json = nn.to_json().unwrap();
    println!("Serialized network ({} bytes)", json.len());
    let nn2 = NeuralNetwork::from_json(&json).unwrap();
    let out = nn2.recall(&[1.0, 1.0])[0];
    println!("Loaded network: 1 AND 1 = {:.3} (should be ~1.0)", out);

    println!("\nAll examples completed successfully!");
}
```

Run it using Cargo:

```bash
$ cargo run --example neural-example -p neural
=== XOR Neural Network ===

Training XOR (2 inputs, 12 hidden, 1 output)...
  Epoch  2000: total error = 0.1562
  Epoch  4000: total error = 0.0851
  Epoch  6000: total error = 0.0634
  Epoch  8000: total error = 0.0521
  Epoch 10000: total error = 0.0451

Results:
  0 XOR 0 = 0.008 (expected 0)
  1 XOR 0 = 0.989 (expected 1)
  0 XOR 1 = 0.989 (expected 1)
  1 XOR 1 = 0.015 (expected 0)

=== AND Gate ===

Training AND gate...

Results:
  0 AND 0 = 0.000 (expected 0)
  1 AND 0 = 0.009 (expected 0)
  0 AND 1 = 0.010 (expected 0)
  1 AND 1 = 0.986 (expected 1)

=== JSON Serialization ===

Serialized network (1109 bytes)
Loaded network: 1 AND 1 = 0.986 (should be ~1.0)

All examples completed successfully!
```

The network achieves near-perfect XOR outputs: inputs that should produce 1 produce about 0.99, and inputs that should produce 0 produce about 0.01. (Exact numbers vary from run to run because the weights start random.) The printed epoch error, now measured after each epoch's four updates, decreases as the weights improve. The AND gate, which is linearly separable, is learned even more easily, and the final lines show that a network saved with `to_json` and reloaded with `from_json` gives the same answers. Why 12 hidden neurons? XOR needs only two in principle, but extra hidden neurons make training far less sensitive to unlucky random starting weights.


## Wrap-up

You just implemented, from scratch, the algorithm that launched the modern AI era. The backpropagation network in this chapter uses the same fundamental mathematics as the multi-billion-parameter models behind today's AI assistants — forward pass through weighted linear combinations and sigmoid activations, backward pass using the chain rule to compute gradients, gradient descent to update weights. The only differences are scale (12 hidden neurons vs. hundreds of billions of parameters), architecture (one hidden layer vs. dozens of transformer blocks), and activation function (sigmoid vs. ReLU and its variants).

The Rust implementation demonstrates patterns that recur throughout systems programming: a pure `&self` forward pass that any number of callers can share, `&mut self` only where weights actually change, `#[serde(skip)]` for clean separation of persistent and transient data, and `Vec<Vec<f64>>` as a readable if not maximally performant matrix representation. For production-scale neural networks in Rust, look at the [candle](https://github.com/huggingface/candle) library from Hugging Face, which provides GPU-accelerated tensor operations using the same ownership principles.

The next chapter shifts from learning to reasoning: how do we represent and manipulate probability distributions in Rust? Bayesian inference, the mathematical framework that underlies spam filters, medical diagnostics, A/B testing, and probabilistic machine learning, gives us a principled way to update beliefs as evidence arrives — and produces results that are both more interpretable and more robust than neural networks for many small-data problems.
