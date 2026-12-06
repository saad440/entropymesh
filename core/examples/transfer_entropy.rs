//! Directed information between delayed signals.
//!
//! The delayed-driver control draws seeded independent fair source bits and
//! forms the target by delaying the source one step and adding independent
//! Bernoulli noise: `X_{t+1} = Y_t XOR N_t`. At history length one the
//! population forward transfer entropy is `1 - h2(p)` bits, where `h2` is
//! the binary entropy function, and the reverse direction is zero.
//!
//! The experiment reports plug-in estimates in bits with sample counts and
//! the seed, compares them to the population values, and repeats the
//! measurement against an unrelated target drawn from an independent
//! stream. Estimates are finite-sample statistics: they fluctuate, and the
//! plug-in estimator is biased at short lengths. A positive transfer
//! entropy is a statistical association over the aligned samples, not proof
//! of physical causation. Time-lagged pairwise mutual information is a
//! different quantity that this experiment deliberately does not report.
//!
//! Run with `make transfer`.

use entropymesh_core::{
    sequences::delayed_xor_driver,
    transfer_entropy,
};

/// Aligned samples per series.
const LENGTH: usize = 400_000;
/// Seed for the delayed driver. The unrelated control uses `SEED + 1`.
const SEED: u64 = 42;

fn binary_entropy(probability: f64) -> f64 {
    if probability <= 0.0 || probability >= 1.0 {
        return 0.0;
    }
    -probability * probability.log2() - (1.0 - probability) * (1.0 - probability).log2()
}

fn main() {
    println!("estimator: discrete plug-in symbol counts, log base 2, units: bits");
    println!("delayed driver X_t+1 = Y_t XOR N_t, N Bernoulli(p), history length k = 1");
    println!("samples per series: {LENGTH}, aligned estimation samples: {}, seed: {SEED}", LENGTH - 1);
    println!();
    println!("  p     TE(Y->X)   1 - h2(p)   TE(X->Y)   unrelated target");
    for &probability in &[0.0, 0.1, 0.5] {
        let (source, target) = delayed_xor_driver(LENGTH, probability, SEED);
        let forward = transfer_entropy(&target, &source, 1).unwrap();
        let reverse = transfer_entropy(&source, &target, 1).unwrap();
        let (_, unrelated_target) = delayed_xor_driver(LENGTH, probability, SEED + 1);
        let unrelated = transfer_entropy(&unrelated_target, &source, 1).unwrap();
        println!(
            "  {probability:.1}   {forward:.6}   {:.6}    {reverse:.6}   {unrelated:.6}",
            1.0 - binary_entropy(probability)
        );
    }
    println!();
    println!("Forward estimates track the population value 1 - h2(p). The reverse");
    println!("direction and the unrelated target stay near zero up to finite-sample");
    println!("bias and fluctuation. Shorter traces drift further from these values.");
}
