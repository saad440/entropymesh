//! Finite-history active information storage experiment.
//!
//! Two deterministic binary controls have identical marginal entropy but
//! different temporal organization:
//!
//! - the alternating control `0101...0` is fully predictable from its last
//!   symbol alone
//! - the repeated `0011` control is one-step independent. Its next symbol is
//!   not predictable from the last symbol. A two-symbol history fully
//!   predicts it.
//!
//! The experiment reports plug-in estimates in bits over aligned adjacent
//! samples without wraparound. The repeated `0011` control is deterministic
//! and periodic. Its one-step statistics must not be read as its entropy
//! rate.
//!
//! Run with `make ais`.

use entropymesh_core::{
    conditional_entropy, entropy, mutual_information,
    sequences::{alternating, history_pairs, repeated_block},
};

/// 2m = 4k = 64 aligned samples, so both controls have balanced marginals at
/// history length one.
const LENGTH: usize = 65;

fn report(name: &str, samples: &[u8], history_len: usize) {
    let (histories, nexts) = history_pairs(samples, history_len);
    let marginal = entropy(&nexts).unwrap();
    let residual = conditional_entropy(&nexts, &histories).unwrap();
    let stored = mutual_information(&nexts, &histories).unwrap();
    println!(
        "{name}: sequence length {}, history length k = {history_len}, aligned next-symbol samples = {}",
        samples.len(),
        nexts.len(),
    );
    println!("  H(X_t+1)             = {marginal:.6} bits");
    println!("  H(X_t+1 | history_k) = {residual:.6} bits");
    println!(
        "  I(X_t+1 ; history_k) = {stored:.6} bits (active information storage)"
    );
}

fn main() {
    let alternating_control = alternating(LENGTH);
    let block = [0u8, 0, 1, 1];
    let repeated_control = repeated_block(&block, (LENGTH - 1) / block.len());

    println!("estimator: discrete plug-in symbol counts, log base 2, units: bits");
    println!();
    report("alternating   k=1", &alternating_control, 1);
    println!();
    report("repeated 0011 k=1", &repeated_control, 1);
    println!();
    println!("embedding demonstration: history length k = 2");
    report("alternating   k=2", &alternating_control, 2);
    report("repeated 0011 k=2", &repeated_control, 2);
    println!();
    println!("Both controls carry one bit of marginal entropy per symbol. Their one-step");
    println!("predictability differs completely, and the 0011 control becomes predictable");
    println!("only at history length two. Active information storage at a chosen history");
    println!("length is a finite-sample estimate. It does not replace the entropy rate or");
    println!("classify the process as random.");
}
