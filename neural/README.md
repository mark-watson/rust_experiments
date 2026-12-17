# neural

A backpropagation neural network with one hidden layer, ported from the Java `neuralnetworks/Neural_1H` class.

## Rust Concepts Covered

| Concept | Where |
|---------|-------|
| 2D `Vec<Vec<f64>>` | Weight matrices W1, W2 |
| `serde` derive macros | `#[derive(Serialize, Deserialize)]` for save/load |
| `serde_json` | JSON serialization of trained networks |
| `#[serde(skip)]` | Excluding transient fields from serialization |
| `rand` crate | Random weight initialization |
| `f64` math | Sigmoid, derivatives, matrix multiply |
| `Result<T, E>` | Error handling for serialization |

## Architecture

```
Input Layer (n) → Hidden Layer (h) → Output Layer (m)
     W1 [n×h]         W2 [h×m]
```

- Sigmoid activation function
- Online learning (one example per train step)
- Backpropagation gradient descent

## API

| Function | Description |
|----------|-------------|
| `NeuralNetwork::new(inputs, hidden, outputs)` | Create network |
| `nn.add_training_example(input, output)` | Add training pair |
| `nn.train()` | Train on one example, returns error |
| `nn.recall(input)` | Forward pass → output |
| `nn.to_json()` | Serialize to JSON string |
| `NeuralNetwork::from_json(json)` | Deserialize from JSON |

## Build & Test

```bash
cargo test -p neural
```

## Example

```rust
use neural::NeuralNetwork;

let mut nn = NeuralNetwork::new(2, 8, 1);
nn.add_training_example(&[0.0, 0.0], &[0.0]);
nn.add_training_example(&[1.0, 0.0], &[1.0]);
nn.add_training_example(&[0.0, 1.0], &[1.0]);
nn.add_training_example(&[1.0, 1.0], &[0.0]);

for _ in 0..10000 {
    nn.train();
}

let result = nn.recall(&[1.0, 0.0]);
println!("1 XOR 0 = {:.3}", result[0]); // ~1.0
```

Run the full example:

```bash
cargo run --example neural-example
```

## Source

Ported from [Java-AI-Book/source-code/neuralnetworks](https://github.com/mark-watson/Java-AI-Book).

## License

Copyright Mark Watson. Apache 2 License.
