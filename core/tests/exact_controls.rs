//! Exact controls for the discrete estimators. Each empirical distribution is
//! constructed so the reported quantity has a known value in bits.

use entropymesh_core::{
    conditional_entropy, entropy, joint_entropy, mutual_information, CoreError,
};

const TOL: f64 = 1e-12;

fn approx(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= TOL,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn constant_sequence_has_zero_entropy() {
    approx(entropy(&[7, 7, 7, 7]).unwrap(), 0.0);
}

#[test]
fn balanced_binary_sequence_has_one_bit_entropy() {
    approx(entropy(&[0, 1, 0, 1]).unwrap(), 1.0);
    approx(entropy(&[1, 0]).unwrap(), 1.0);
}

#[test]
fn uniform_four_symbol_sequence_has_two_bit_entropy() {
    approx(entropy(&[0, 1, 2, 3]).unwrap(), 2.0);
}

#[test]
fn skewed_sequence_matches_closed_form() {
    // H = -(2/3) log2(2/3) - (1/3) log2(1/3)
    let two_thirds = 2.0f64 / 3.0;
    let one_third = 1.0f64 / 3.0;
    let expected = -two_thirds * two_thirds.log2() - one_third * one_third.log2();
    approx(entropy(&[0, 0, 1]).unwrap(), expected);
}

#[test]
fn independent_binary_pairs_have_unit_conditional_and_zero_mi() {
    // (X, Y) enumerates all four binary pairs equally.
    let x = [0, 0, 1, 1];
    let y = [0, 1, 0, 1];
    approx(joint_entropy(&x, &y).unwrap(), 2.0);
    approx(conditional_entropy(&x, &y).unwrap(), 1.0);
    approx(mutual_information(&x, &y).unwrap(), 0.0);
}

#[test]
fn identical_and_inverted_pairs_are_deterministic() {
    let x = [0, 1, 0, 1];
    let same = [0, 1, 0, 1];
    let not = [1, 0, 1, 0];
    for y in [&same, &not] {
        approx(joint_entropy(&x, y).unwrap(), 1.0);
        approx(conditional_entropy(&x, y).unwrap(), 0.0);
        approx(mutual_information(&x, y).unwrap(), 1.0);
    }
}

#[test]
fn xor_joint_information_control() {
    // C = A XOR B with (A, B) uniform: I(A;C) = I(B;C) = 0, I((A,B);C) = 1.
    let a = [0, 0, 1, 1];
    let b = [0, 1, 0, 1];
    let c = [0, 1, 1, 0];
    approx(mutual_information(&a, &c).unwrap(), 0.0);
    approx(mutual_information(&b, &c).unwrap(), 0.0);
    let ab = [(0u8, 0u8), (0, 1), (1, 0), (1, 1)];
    approx(mutual_information(&ab, &c).unwrap(), 1.0);
}

#[test]
fn mutual_information_is_symmetric_and_matches_entropy_identity() {
    let x = [0u8, 0, 0, 1, 2];
    let y = [0u8, 0, 1, 1, 1];
    approx(
        mutual_information(&x, &y).unwrap(),
        mutual_information(&y, &x).unwrap(),
    );
    let expected = entropy(&x).unwrap() + entropy(&y).unwrap() - joint_entropy(&x, &y).unwrap();
    approx(mutual_information(&x, &y).unwrap(), expected);
}

#[test]
fn conditional_entropy_matches_direct_conditional_counts() {
    // y=0 determines x; y=1 leaves x uniform, so H(X|Y) = (2/3) * 1 bit.
    let x = [0u8, 0, 1];
    let y = [0u8, 1, 1];
    approx(conditional_entropy(&x, &y).unwrap(), 2.0 / 3.0);
}

#[test]
fn empty_inputs_are_rejected() {
    assert_eq!(entropy::<u8>(&[]), Err(CoreError::EmptyInput));
    assert_eq!(
        joint_entropy::<u8, u8>(&[], &[]),
        Err(CoreError::EmptyInput)
    );
    assert_eq!(
        mutual_information::<u8, u8>(&[], &[]),
        Err(CoreError::EmptyInput)
    );
    assert_eq!(
        conditional_entropy::<u8, u8>(&[], &[]),
        Err(CoreError::EmptyInput)
    );
}

#[test]
fn mismatched_lengths_are_rejected() {
    let x = [0u8, 1];
    let y = [0u8, 1, 0];
    let expected = || CoreError::LengthMismatch { x_len: 2, y_len: 3 };
    assert_eq!(joint_entropy(&x, &y), Err(expected()));
    assert_eq!(mutual_information(&x, &y), Err(expected()));
    assert_eq!(conditional_entropy(&x, &y), Err(expected()));
}
