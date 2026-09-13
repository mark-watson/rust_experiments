//! Integration tests with detailed printouts demonstrating interesting
//! probability and statistics results.
//!
//! Run with: cargo test -p probability -- --nocapture

use probability::bayes::BayesModel;
use probability::correlation::{correlation_matrix, mean, pearson_r, spearman_rho, std_dev};
use probability::frequentist::{
    chi_squared_test, confidence_interval_proportion, phi_approx, z_score, z_test_proportion,
};

// =========================================================================
// Bayesian inference demonstrations
// =========================================================================

#[test]
fn demo_medical_screening_bayes() {
    println!("\n{}", "=".repeat(70));
    println!("  BAYESIAN ANALYSIS: Medical Screening Test");
    println!("{}\n", "=".repeat(70));

    println!("Scenario:");
    println!("  A rare disease affects 0.1% of the population.");
    println!("  A screening test has:");
    println!("    • Sensitivity (true-positive rate):  99%");
    println!("    • False-positive rate:                5%");
    println!();
    println!("Question: if a patient tests POSITIVE, what is the probability");
    println!("that they actually have the disease?\n");

    let prevalence = 0.001;
    let sensitivity = 0.99;
    let false_positive_rate = 0.05;

    let mut model =
        BayesModel::new(vec![("disease", prevalence), ("healthy", 1.0 - prevalence)]).unwrap();

    println!("Prior probabilities:");
    print!("{model}");

    model
        .update("positive_test", |hypothesis, _evidence| match hypothesis {
            "disease" => sensitivity,
            "healthy" => false_positive_rate,
            _ => 0.0,
        })
        .unwrap();

    println!("After a POSITIVE test result:");
    print!("{model}");

    let (map_hyp, map_prob) = model.maximum_a_posteriori().unwrap();
    println!("MAP hypothesis: {map_hyp} ({:.2}%)\n", map_prob * 100.0);

    let p_disease = model.posterior("disease").unwrap();
    println!("Key insight: despite 99% sensitivity, a positive test");
    println!(
        "only yields about {:.1}% probability of disease because the",
        p_disease * 100.0
    );
    println!("disease is so rare (0.1% prevalence). This is exactly");
    println!("the kind of counter-intuitive result Bayes' Theorem reveals.\n");

    assert!(p_disease > 0.015 && p_disease < 0.025);
}

#[test]
fn demo_sequential_bayesian_updates() {
    println!("\n{}", "=".repeat(70));
    println!("  SEQUENTIAL BAYESIAN UPDATES: Coin Fairness");
    println!("{}\n", "=".repeat(70));

    println!("Scenario: we have a coin that is either fair (P(H)=0.5)");
    println!("or biased (P(H)=0.8). We start with equal prior belief.\n");

    let mut model = BayesModel::new(vec![("fair", 0.5), ("biased", 0.5)]).unwrap();

    let observations = ["H", "H", "T", "H", "H", "H", "H", "T", "H", "H"];

    println!("Starting priors:");
    print!("{model}");

    for (i, obs) in observations.iter().enumerate() {
        model
            .update(obs, |hyp, evidence| {
                let p_heads = match hyp {
                    "fair" => 0.5,
                    "biased" => 0.8,
                    _ => 0.0,
                };
                if evidence == "H" {
                    p_heads
                } else {
                    1.0 - p_heads
                }
            })
            .unwrap();

        println!(
            "After flip {} ({}): P(fair) = {:.4}, P(biased) = {:.4}",
            i + 1,
            obs,
            model.posterior("fair").unwrap(),
            model.posterior("biased").unwrap(),
        );
    }

    let final_p = model.posterior("biased").unwrap();
    println!(
        "\nAfter {} flips ({} heads, {} tails):",
        observations.len(),
        observations.iter().filter(|&&x| x == "H").count(),
        observations.iter().filter(|&&x| x == "T").count(),
    );
    println!("P(biased) = {:.4} ({:.1}%)\n", final_p, final_p * 100.0);
    println!("The evidence shifts our belief toward the biased hypothesis");
    println!("because we saw 8/10 heads — closer to the biased coin's 80% rate.\n");
}

#[test]
fn demo_three_hypotheses() {
    println!("\n{}", "=".repeat(70));
    println!("  BAYESIAN INFERENCE: Three Competing Hypotheses");
    println!("{}\n", "=".repeat(70));

    println!("Scenario: a factory has three machines (A, B, C) that produce");
    println!("widgets. Based on production volume, the prior probability that");
    println!("a randomly chosen widget came from each machine is:");
    println!("  Machine A: 50%, Machine B: 30%, Machine C: 20%\n");
    println!("Defect rates:");
    println!("  Machine A: 1%, Machine B: 5%, Machine C: 10%\n");
    println!("A widget is found to be DEFECTIVE. Which machine made it?\n");

    let mut model = BayesModel::new(vec![
        ("machine_A", 0.50),
        ("machine_B", 0.30),
        ("machine_C", 0.20),
    ])
    .unwrap();

    println!("Prior probabilities:");
    print!("{model}");

    model
        .update("defective", |hyp, _| match hyp {
            "machine_A" => 0.01,
            "machine_B" => 0.05,
            "machine_C" => 0.10,
            _ => 0.0,
        })
        .unwrap();

    println!("After observing a DEFECTIVE widget:");
    print!("{model}");

    let (map_hyp, map_prob) = model.maximum_a_posteriori().unwrap();
    println!(
        "Most likely source: {} ({:.1}%)\n",
        map_hyp,
        map_prob * 100.0
    );

    println!("Even though Machine A produces the most widgets, the defect");
    println!("is most likely from Machine B or C due to their higher defect rates.");
    println!("Bayes' Theorem balances volume against quality.\n");
}

// =========================================================================
// Correlation demonstrations
// =========================================================================

#[test]
fn demo_correlation_examples() {
    println!("\n{}", "=".repeat(70));
    println!("  CORRELATION ANALYSIS: Various Relationships");
    println!("{}\n", "=".repeat(70));

    // 1. Perfect linear
    let xs = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    let ys: Vec<f64> = xs.iter().map(|x| 2.0 * x + 1.0).collect();
    let r = pearson_r(&xs, &ys).unwrap();
    println!("1. Perfect linear relationship (y = 2x + 1):");
    println!("   Pearson r = {:.6}\n", r);
    assert!((r - 1.0).abs() < 1e-10);

    // 2. Negative linear
    let ys_neg: Vec<f64> = xs.iter().map(|x| -3.0 * x + 50.0).collect();
    let r_neg = pearson_r(&xs, &ys_neg).unwrap();
    println!("2. Perfect negative linear (y = -3x + 50):");
    println!("   Pearson r = {:.6}\n", r_neg);
    assert!((r_neg - (-1.0)).abs() < 1e-10);

    // 3. Quadratic (zero linear correlation)
    let xs_sym = vec![-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0];
    let ys_quad: Vec<f64> = xs_sym.iter().map(|x| x * x).collect();
    let r_quad = pearson_r(&xs_sym, &ys_quad).unwrap();
    println!("3. Quadratic relationship (y = x²):");
    println!("   Pearson r  = {:.6}", r_quad);
    println!(
        "   Spearman ρ = {:.6}",
        spearman_rho(&xs_sym, &ys_quad).unwrap()
    );
    println!("   → Zero linear correlation despite a perfect relationship!");
    println!("   → Spearman captures monotonic portion only.\n");

    // 4. Realistic data: study hours vs exam scores
    let hours = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    let scores = vec![45.0, 55.0, 50.0, 60.0, 65.0, 68.0, 72.0, 78.0, 82.0, 90.0];
    let r_study = pearson_r(&hours, &scores).unwrap();
    let rho_study = spearman_rho(&hours, &scores).unwrap();
    println!("4. Study hours vs exam scores:");
    println!("   Hours:  {:?}", hours);
    println!("   Scores: {:?}", scores);
    println!("   Pearson r  = {:.4}", r_study);
    println!("   Spearman ρ = {:.4}", rho_study);
    println!("   → Strong positive correlation (more study → better scores)");
    println!("   → But remember: correlation ≠ causation!\n");

    // 5. Ice cream sales vs drowning deaths (classic spurious correlation)
    let temperature = vec![60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0];
    let ice_cream = vec![100.0, 150.0, 200.0, 280.0, 350.0, 400.0, 450.0];
    let drownings = vec![2.0, 3.0, 5.0, 7.0, 9.0, 11.0, 12.0];
    let r_spurious = pearson_r(&ice_cream, &drownings).unwrap();
    println!("5. Ice cream sales vs drowning deaths (spurious correlation!):");
    println!("   Pearson r = {:.4}", r_spurious);
    println!("   → High correlation, but ice cream doesn't cause drowning.");
    println!("   → The confounder is temperature (hot weather → more of both).\n");

    // 6. Correlation matrix
    println!("6. Correlation matrix (temperature, ice cream, drownings):");
    let data = vec![
        ("temperature", temperature),
        ("ice_cream", ice_cream),
        ("drownings", drownings),
    ];
    let matrix = correlation_matrix(&data).unwrap();
    for entry in &matrix {
        println!("   {entry}");
    }
    println!();
}

#[test]
fn demo_descriptive_stats() {
    println!("\n{}", "=".repeat(70));
    println!("  DESCRIPTIVE STATISTICS");
    println!("{}\n", "=".repeat(70));

    let data_sets: Vec<(&str, Vec<f64>)> = vec![
        (
            "Exam scores",
            vec![72.0, 85.0, 90.0, 88.0, 76.0, 95.0, 80.0, 82.0, 70.0, 92.0],
        ),
        (
            "Daily temperatures (°F)",
            vec![68.0, 72.0, 75.0, 71.0, 69.0, 73.0, 74.0, 70.0],
        ),
        (
            "Reaction times (ms)",
            vec![250.0, 310.0, 280.0, 295.0, 305.0, 270.0, 290.0, 285.0],
        ),
    ];

    for (name, data) in &data_sets {
        let m = mean(data);
        let sd = std_dev(data);
        let min = data.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = data.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        println!("{name}:");
        println!("  Data: {:?}", data);
        println!("  n = {}", data.len());
        println!("  Mean = {:.2}", m);
        println!("  Std Dev = {:.2}", sd);
        println!("  Range: [{:.1}, {:.1}]", min, max);
        println!();
    }
}

// =========================================================================
// Frequentist demonstrations
// =========================================================================

#[test]
fn demo_normal_cdf() {
    println!("\n{}", "=".repeat(70));
    println!("  STANDARD NORMAL CDF TABLE");
    println!("{}\n", "=".repeat(70));

    println!("  z      Φ(z)       1−Φ(z)");
    println!("  ─────  ─────────  ─────────");
    for z_val in &[
        -3.0, -2.576, -2.0, -1.96, -1.0, 0.0, 1.0, 1.96, 2.0, 2.576, 3.0,
    ] {
        let cdf = phi_approx(*z_val);
        println!("  {:+6.3}  {:.7}  {:.7}", z_val, cdf, 1.0 - cdf);
    }
    println!();
    println!(
        "Notable: Φ(1.96) = {:.5} → 95% of data is within ±1.96σ",
        phi_approx(1.96)
    );
    println!(
        "         Φ(2.576) = {:.5} → 99% of data is within ±2.576σ\n",
        phi_approx(2.576)
    );
}

#[test]
fn demo_z_scores() {
    println!("\n{}", "=".repeat(70));
    println!("  Z-SCORE EXAMPLES");
    println!("{}\n", "=".repeat(70));

    // IQ scores: mean=100, std=15
    let scores = [85.0, 100.0, 115.0, 130.0, 145.0];
    println!("IQ scores (mean=100, σ=15):\n");
    for score in &scores {
        let z = z_score(*score, 100.0, 15.0);
        let percentile = phi_approx(z) * 100.0;
        println!(
            "  IQ {:.0}: z = {:+.2}, percentile = {:.1}%",
            score, z, percentile
        );
    }
    println!();

    // Height example
    println!("Adult male height (mean=70 inches, σ=3 inches):\n");
    for height in &[64.0, 67.0, 70.0, 73.0, 76.0] {
        let z = z_score(*height, 70.0, 3.0);
        let percentile = phi_approx(z) * 100.0;
        println!(
            "  {:.0}\" ({:.0} cm): z = {:+.2}, percentile = {:.1}%",
            height,
            height * 2.54,
            z,
            percentile
        );
    }
    println!();
}

#[test]
fn demo_z_test_coin_flip() {
    println!("\n{}", "=".repeat(70));
    println!("  Z-TEST: Is This Coin Fair?");
    println!("{}\n", "=".repeat(70));

    let trials = [
        (52, 100, "Slightly suspicious"),
        (60, 100, "Getting suspicious"),
        (70, 100, "Very suspicious"),
        (550, 1000, "Large sample, slight bias"),
        (510, 1000, "Large sample, tiny bias"),
    ];

    for (heads, flips, description) in &trials {
        let result = z_test_proportion(*heads, *flips, 0.5);
        let observed_rate = *heads as f64 / *flips as f64;
        let significant = if result.p_value < 0.05 {
            "REJECT H₀ (significant)"
        } else {
            "FAIL TO REJECT H₀"
        };
        println!("{description}:");
        println!("  {heads}/{flips} heads ({:.1}%)", observed_rate * 100.0,);
        println!("  {result}");
        println!("  → {significant}\n");
    }
}

#[test]
fn demo_chi_squared_die() {
    println!("\n{}", "=".repeat(70));
    println!("  CHI-SQUARED TEST: Is This Die Fair?");
    println!("{}\n", "=".repeat(70));

    // Fair-looking die
    let observed_fair = vec![18.0, 16.0, 15.0, 17.0, 19.0, 15.0];
    let expected = vec![100.0 / 6.0; 6];
    let result = chi_squared_test(&observed_fair, &expected);
    println!("Test 1: 100 rolls, fairly even distribution");
    println!("  Face:     1     2     3     4     5     6");
    println!(
        "  Observed: {:5.0} {:5.0} {:5.0} {:5.0} {:5.0} {:5.0}",
        observed_fair[0],
        observed_fair[1],
        observed_fair[2],
        observed_fair[3],
        observed_fair[4],
        observed_fair[5]
    );
    println!(
        "  Expected: {:5.1} {:5.1} {:5.1} {:5.1} {:5.1} {:5.1}",
        expected[0], expected[1], expected[2], expected[3], expected[4], expected[5]
    );
    println!("  {result}");
    println!(
        "  → {}\n",
        if result.p_value < 0.05 {
            "REJECT H₀ — die appears loaded"
        } else {
            "FAIL TO REJECT H₀ — die appears fair"
        }
    );

    // Loaded die — 6 comes up way too often
    let observed_loaded = vec![10.0, 8.0, 12.0, 9.0, 11.0, 50.0];
    let expected2 = vec![100.0 / 6.0; 6];
    let result2 = chi_squared_test(&observed_loaded, &expected2);
    println!("Test 2: 100 rolls, suspicious number of 6s");
    println!("  Face:     1     2     3     4     5     6");
    println!(
        "  Observed: {:5.0} {:5.0} {:5.0} {:5.0} {:5.0} {:5.0}",
        observed_loaded[0],
        observed_loaded[1],
        observed_loaded[2],
        observed_loaded[3],
        observed_loaded[4],
        observed_loaded[5]
    );
    println!("  {result2}");
    println!(
        "  → {}\n",
        if result2.p_value < 0.05 {
            "REJECT H₀ — die appears loaded!"
        } else {
            "FAIL TO REJECT H₀"
        }
    );
}

#[test]
fn demo_confidence_intervals() {
    println!("\n{}", "=".repeat(70));
    println!("  WILSON CONFIDENCE INTERVALS FOR PROPORTIONS");
    println!("{}\n", "=".repeat(70));

    let cases = [
        (30, 100, 0.95, "30% success rate, n=100"),
        (3, 10, 0.95, "30% success rate, n=10 (small sample)"),
        (300, 1000, 0.95, "30% success rate, n=1000 (large sample)"),
        (1, 100, 0.95, "1% success rate (extreme proportion)"),
        (50, 100, 0.99, "50% success rate, 99% confidence"),
    ];

    for (successes, n, confidence, description) in &cases {
        let ci = confidence_interval_proportion(*successes, *n, *confidence);
        let point_est = *successes as f64 / *n as f64;
        let width = ci.upper - ci.lower;
        println!("{description}:");
        println!("  Point estimate: {:.1}%", point_est * 100.0);
        println!("  {ci}");
        println!("  Interval width: {:.2}%\n", width * 100.0);
    }

    println!("Notice how the interval narrows with larger samples, and");
    println!("widens with higher confidence levels. The Wilson interval");
    println!("is especially well-behaved for extreme proportions (near 0% or 100%).\n");
}

#[test]
fn demo_medical_screening_frequentist() {
    println!("\n{}", "=".repeat(70));
    println!("  FREQUENTIST ANALYSIS: Medical Screening Test");
    println!("{}\n", "=".repeat(70));

    let prevalence: f64 = 0.001;
    let sensitivity: f64 = 0.99;
    let false_positive_rate: f64 = 0.05;
    let n: usize = 100_000;

    println!("Simulating N = {n} individuals...\n");

    // Deterministic simulation using expected values
    let sick = (n as f64 * prevalence).round() as usize;
    let healthy = n - sick;
    let tp = (sick as f64 * sensitivity).round() as usize;
    let fn_ = sick - tp;
    let fp = (healthy as f64 * false_positive_rate).round() as usize;
    let tn = healthy - fp;

    println!("--- 1. Confusion Matrix ---");
    println!("                Disease+   Disease−");
    println!("  Test+   (TP)  {:>7}   (FP) {:>7}", tp, fp);
    println!("  Test−   (FN)  {:>7}   (TN) {:>7}", fn_, tn);
    println!("  Total:  sick = {sick}, healthy = {healthy}\n");

    // Chi-squared test of independence
    let positives = tp + fp;
    let negatives = fn_ + tn;
    let disease_pos = tp + fn_;
    let disease_neg = fp + tn;
    let nf = n as f64;

    let e_tp = (positives as f64 * disease_pos as f64) / nf;
    let e_fp = (positives as f64 * disease_neg as f64) / nf;
    let e_fn = (negatives as f64 * disease_pos as f64) / nf;
    let e_tn = (negatives as f64 * disease_neg as f64) / nf;

    let result = chi_squared_test(
        &[tp as f64, fp as f64, fn_ as f64, tn as f64],
        &[e_tp, e_fp, e_fn, e_tn],
    );

    println!("--- 2. Chi-Squared Test of Independence ---");
    println!("  {result}");
    println!();
    println!("  Interpretation: the test result and disease status");
    println!("  are NOT independent (we reject H₀). But this only");
    println!("  means the *association exists* — it says nothing about");
    println!("  how strong it is or what it means for one patient.\n");

    // PPV
    let ppv = tp as f64 / positives as f64;
    let ci = confidence_interval_proportion(tp, positives, 0.95);
    println!("--- 3. Positive Predictive Value (PPV) ---");
    println!(
        "  PPV = TP / (TP + FP) = {tp} / {positives} = {ppv:.4}  ({:.2}%)",
        ppv * 100.0
    );
    println!("  {ci}\n");

    // Z-test: positive rate vs prevalence
    let z_result = z_test_proportion(positives, n, prevalence);
    println!("--- 4. Z-Test: Positive Rate vs. Prevalence ---");
    println!(
        "  Observed positive rate: {:.4}%",
        positives as f64 / nf * 100.0
    );
    println!(
        "  Hypothesised rate (prevalence): {:.4}%",
        prevalence * 100.0
    );
    println!("  {z_result}");
    println!();
    println!("  The positive rate far exceeds the disease prevalence");
    println!("  because of the 5% false-positive rate — most positives");
    println!("  are healthy people.\n");

    // Bayesian comparison
    println!("--- 5. Bayesian vs. Frequentist Side-by-Side ---");
    let mut model =
        BayesModel::new(vec![("disease", prevalence), ("healthy", 1.0 - prevalence)]).unwrap();
    model
        .update("positive", |hyp, _| match hyp {
            "disease" => sensitivity,
            "healthy" => false_positive_rate,
            _ => 0.0,
        })
        .unwrap();
    let p_disease = model.posterior("disease").unwrap();
    println!(
        "  Bayesian posterior P(disease | positive test) = {:.4}  ({:.2}%)",
        p_disease,
        p_disease * 100.0
    );
    println!(
        "  Frequentist PPV from simulation              = {:.4}  ({:.2}%)",
        ppv,
        ppv * 100.0
    );
    println!();
    println!("  Both frameworks agree: a positive test on a rare disease");
    println!("  gives only about 2% probability of actual illness.");
    println!("  The chi-squared test's tiny p-value is real but misleading");
    println!("  if taken as evidence that the test is *useful* for diagnosis.\n");

    println!("{}", "=".repeat(70));
    println!("  Key lesson: statistical significance (small p-value) and");
    println!("  practical significance (high PPV) are different things.");
    println!("{}\n", "=".repeat(70));
}
