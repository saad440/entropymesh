//! Deterministic control sequences and history alignment for experiments.
//!
//! These sequences have exactly known structure. They are fixtures for
//! reproducible experiments. Statistical randomness claims do not apply to
//! them.

use alloc::vec::Vec;

/// Alternating binary sequence `0, 1, 0, 1, ...` starting at zero.
///
/// For an odd length the sequence begins and ends at zero. The aligned
/// adjacent-pair marginals are then balanced.
///
/// # Examples
///
/// ```
/// use entropymesh_core::sequences::alternating;
///
/// assert_eq!(alternating(5), vec![0, 1, 0, 1, 0]);
/// ```
pub fn alternating(length: usize) -> Vec<u8> {
    (0..length).map(|index| (index % 2) as u8).collect()
}

/// `repetitions` copies of `block`, terminated by the block's first symbol.
///
/// The result therefore ends where it begins. For the block `0011` this is
/// the classic balanced transition control. Its next symbol is independent
/// of the last one. A two-symbol history fully predicts it.
///
/// # Examples
///
/// ```
/// use entropymesh_core::sequences::repeated_block;
///
/// assert_eq!(repeated_block(&[0, 0, 1, 1], 2), vec![0, 0, 1, 1, 0, 0, 1, 1, 0]);
/// ```
///
/// # Panics
///
/// Panics if `block` is empty.
pub fn repeated_block(block: &[u8], repetitions: usize) -> Vec<u8> {
    assert!(!block.is_empty(), "block must not be empty");
    let mut sequence = Vec::with_capacity(block.len() * repetitions + 1);
    for _ in 0..repetitions {
        sequence.extend_from_slice(block);
    }
    sequence.push(block[0]);
    sequence
}

/// Splits `samples` into aligned `(history, next)` pairs, where each history
/// is a slice of `history_len` symbols ending immediately before the next
/// symbol.
///
/// With `n` samples and history length `k` there are `n - k` pairs. The next
/// symbol of a pair sits at index `t`, with `t` running from `k` to `n - 1`.
/// The ends are used without wraparound. The first `k` samples appear only
/// inside histories. The final sample appears only as a next symbol.
///
/// The symbol type is generic, so quantized samples mapped to integer
/// lattice indices can be aligned directly.
///
/// # Examples
///
/// ```
/// use entropymesh_core::sequences::history_pairs;
///
/// let (histories, nexts) = history_pairs(&[0u8, 1, 0, 1], 2);
/// assert_eq!(histories, vec![&[0u8, 1][..], &[1u8, 0][..]]);
/// assert_eq!(nexts, vec![0u8, 1]);
/// ```
///
/// # Panics
///
/// Panics if `history_len` is zero or the sequence is not longer than the
/// history.
pub fn history_pairs<S: Copy>(samples: &[S], history_len: usize) -> (Vec<&[S]>, Vec<S>) {
    assert!(history_len >= 1, "history length must be at least one");
    assert!(
        samples.len() > history_len,
        "sequence must be longer than the history"
    );
    let mut histories = Vec::with_capacity(samples.len() - history_len);
    let mut nexts = Vec::with_capacity(samples.len() - history_len);
    for end in history_len..samples.len() {
        histories.push(&samples[end - history_len..end]);
        nexts.push(samples[end]);
    }
    (histories, nexts)
}
