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
