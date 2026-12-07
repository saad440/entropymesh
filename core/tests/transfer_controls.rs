//! Exact and statistical controls for history alignment and finite-history
//! transfer entropy. Deterministic sequences give exact known values. The
//! seeded delayed-driver control is compared against its population value
//! within a stated tolerance.

use entropymesh_core::{
    mutual_information,
    sequences::{alternating, delayed_xor_driver, repeated_block},
    transfer_entropy, CoreError,
};

const TOL: f64 = 1e-12;

/// Sample count for the seeded delayed-driver controls. The tolerance below
/// is stated against this count: shorter samples fluctuate further from the
/// population values.
const SAMPLES: usize = 400_000;

/// Tolerance for the seeded statistical controls. It covers finite-sample
/// fluctuation and the plug-in estimator's small positive bias at this
/// sample count.
const NOISE_TOL: f64 = 0.01;

fn approx(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= TOL,
        "expected {expected}, got {actual}"
    );
}

fn binary_entropy(probability: f64) -> f64 {
    if probability <= 0.0 || probability >= 1.0 {
        return 0.0;
    }
    -probability * probability.log2() - (1.0 - probability) * (1.0 - probability).log2()
}

#[test]
fn delayed_repeated_block_has_unit_forward_transfer_entropy() {
    // The target repeats the source one step behind, so the source's
    // present symbol determines the target's next symbol. The target's own
    // one-step history does not.
    let source = repeated_block(&[0, 0, 1, 1], 2);
    let mut target = vec![1u8];
    target.extend_from_slice(&source[..source.len() - 1]);
    approx(transfer_entropy(&target, &source, 1).unwrap(), 1.0);
}

#[test]
fn pairwise_lagged_mi_and_transfer_entropy_disagree_on_a_delayed_alternation() {
    // target[t] = 1 - target[t - 1] and source[t] = 1 - target[t]. Each
    // series is fully determined by its own previous symbol, so neither
    // gains predictive information from the other, while the time-lagged
    // pairwise mutual information is one bit in both directions. The two
    // quantities answer different questions and must not be equated.
    // Odd length: the aligned lagged pairs then have balanced marginals, so
    // the pairwise mutual information is exactly one bit.
    let target = alternating(9);
    let source: Vec<u8> = target.iter().map(|symbol| 1 - *symbol).collect();
    let end = target.len() - 1;
    approx(
        mutual_information(&target[1..], &source[..end]).unwrap(),
        1.0,
    );
    approx(transfer_entropy(&target, &source, 1).unwrap(), 0.0);
    approx(transfer_entropy(&source, &target, 1).unwrap(), 0.0);
}

#[test]
fn delayed_driver_forward_transfer_entropy_tracks_the_population_value() {
    for (probability, expected) in [
        (0.0, 1.0),
        (0.1, 1.0 - binary_entropy(0.1)),
        (0.5, 0.0),
    ] {
        let (source, target) = delayed_xor_driver(SAMPLES, probability, 42);
        let forward = transfer_entropy(&target, &source, 1).unwrap();
        assert!(
            (forward - expected).abs() <= NOISE_TOL,
            "p = {probability}: expected about {expected}, got {forward}"
        );
    }
}

#[test]
fn delayed_driver_reverse_and_unrelated_controls_stay_near_zero() {
    let (source, target) = delayed_xor_driver(SAMPLES, 0.1, 42);
    let reverse = transfer_entropy(&source, &target, 1).unwrap();
    assert!(
        reverse <= NOISE_TOL,
        "reverse direction expected near zero, got {reverse}"
    );
    // An independent stream with a different seed: the source carries no
    // information about it beyond finite-sample bias.
    let (_unrelated_source, unrelated_target) = delayed_xor_driver(SAMPLES, 0.1, 43);
    let unrelated = transfer_entropy(&unrelated_target, &source, 1).unwrap();
    assert!(
        unrelated <= NOISE_TOL,
        "unrelated source expected near zero, got {unrelated}"
    );
}

#[test]
fn transfer_entropy_rejects_degenerate_alignments() {
    let target = [0u8, 1, 0, 1];
    let source = [0u8, 1, 0];
    assert_eq!(
        transfer_entropy(&target, &source, 1),
        Err(CoreError::LengthMismatch { x_len: 4, y_len: 3 })
    );
    assert_eq!(
        transfer_entropy(&target, &target, 0),
        Err(CoreError::InvalidOrder { order: 0 })
    );
    let short = [0u8, 1];
    assert_eq!(
        transfer_entropy(&short, &short, 2),
        Err(CoreError::EmptyInput)
    );
    assert_eq!(
        transfer_entropy::<u8, u8>(&[], &[], 1),
        Err(CoreError::EmptyInput)
    );
}
