//! Structure and exact-value controls for the active information storage
//! experiment. The history-one values are exact by construction because the
//! distributions are balanced and dyadic. At history length two the aligned
//! sample count is odd, so the marginal estimate is compared against an
//! independently computed closed form.

use entropymesh_core::{
    conditional_entropy, entropy, mutual_information,
    sequences::{alternating, history_pairs, repeated_block},
};

const TOL: f64 = 1e-12;
const FINITE_SAMPLE_TOL: f64 = 1e-3;
const LENGTH: usize = 65;
const BLOCK: [u8; 4] = [0, 0, 1, 1];

fn approx(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= TOL,
        "expected {expected}, got {actual}"
    );
}

fn repeated_control() -> Vec<u8> {
    repeated_block(&BLOCK, (LENGTH - 1) / BLOCK.len())
}

/// Closed-form marginal entropy for a `zeros`/`ones` symbol split.
fn split_entropy(zeros: usize, ones: usize) -> f64 {
    let p0 = zeros as f64 / (zeros + ones) as f64;
    let p1 = ones as f64 / (zeros + ones) as f64;
    -p0 * p0.log2() - p1 * p1.log2()
}

fn assert_symbol_split(nexts: &[u8], zeros: usize, ones: usize) {
    let actual_zeros = nexts.iter().filter(|&&symbol| symbol == 0).count();
    assert_eq!((actual_zeros, nexts.len() - actual_zeros), (zeros, ones));
}

#[test]
fn alternating_control_shape() {
    let seq = alternating(LENGTH);
    assert_eq!(seq.len(), LENGTH);
    assert_eq!(seq.first(), Some(&0));
    assert_eq!(seq.last(), Some(&0));
    for pair in seq.windows(2) {
        assert_ne!(pair[0], pair[1]);
    }
}

#[test]
fn repeated_block_control_shape() {
    let seq = repeated_control();
    assert_eq!(seq.len(), LENGTH);
    assert_eq!(seq.first(), Some(&0));
    assert_eq!(seq.last(), Some(&0));
    let mut expected = Vec::new();
    for _ in 0..(LENGTH - 1) / BLOCK.len() {
        expected.extend_from_slice(&BLOCK);
    }
    expected.push(0);
    assert_eq!(seq, expected);
}

#[test]
fn history_pair_counts_and_alignment() {
    let seq = alternating(LENGTH);
    let (histories, nexts) = history_pairs(&seq, 1);
    assert_eq!(histories.len(), LENGTH - 1);
    assert_eq!(nexts.len(), LENGTH - 1);
    for (index, history) in histories.iter().enumerate() {
        assert_eq!(*history, &seq[index..index + 1]);
        assert_eq!(nexts[index], seq[index + 1]);
    }
}

#[test]
fn alternating_control_is_predictable_from_one_symbol() {
    let seq = alternating(LENGTH);
    let (histories, nexts) = history_pairs(&seq, 1);
    approx(entropy(&nexts).unwrap(), 1.0);
    approx(conditional_entropy(&nexts, &histories).unwrap(), 0.0);
    approx(mutual_information(&nexts, &histories).unwrap(), 1.0);
}

#[test]
fn repeated_block_control_is_one_step_independent() {
    let seq = repeated_control();
    let (histories, nexts) = history_pairs(&seq, 1);
    approx(entropy(&nexts).unwrap(), 1.0);
    approx(conditional_entropy(&nexts, &histories).unwrap(), 1.0);
    approx(mutual_information(&nexts, &histories).unwrap(), 0.0);
}

#[test]
fn repeated_block_control_is_predictable_from_two_symbols() {
    let seq = repeated_control();
    let (histories, nexts) = history_pairs(&seq, 2);
    // Each occurring history determines the next symbol, so the residual
    // entropy is exactly zero regardless of history frequencies.
    approx(conditional_entropy(&nexts, &histories).unwrap(), 0.0);
    assert_symbol_split(&nexts, 31, 32);
    let expected_marginal = split_entropy(31, 32);
    approx(entropy(&nexts).unwrap(), expected_marginal);
    let stored = mutual_information(&nexts, &histories).unwrap();
    approx(stored, expected_marginal);
    assert!(
        (stored - 1.0).abs() <= FINITE_SAMPLE_TOL,
        "storage should be near one bit, got {stored}"
    );
}

#[test]
fn alternating_control_stays_predictable_at_two_symbols() {
    let seq = alternating(LENGTH);
    let (histories, nexts) = history_pairs(&seq, 2);
    approx(conditional_entropy(&nexts, &histories).unwrap(), 0.0);
    assert_symbol_split(&nexts, 32, 31);
    let expected_marginal = split_entropy(32, 31);
    let stored = mutual_information(&nexts, &histories).unwrap();
    approx(stored, expected_marginal);
    assert!(
        (stored - 1.0).abs() <= FINITE_SAMPLE_TOL,
        "storage should be near one bit, got {stored}"
    );
}

#[test]
fn history_pairs_align_integer_symbols() {
    // The alignment is symbol-type generic: signed lattice indices from the
    // quantized observation layer align exactly like binary symbols.
    let seq = [10i64, -3, 7, 4];
    let (histories, nexts) = history_pairs(&seq, 2);
    assert_eq!(histories, vec![&[10i64, -3][..], &[-3, 7][..]]);
    assert_eq!(nexts, vec![7, 4]);
}
