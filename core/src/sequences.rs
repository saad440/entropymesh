//! Deterministic control sequences and history alignment for experiments.
//!
//! These sequences have exactly known structure. They are fixtures for
//! reproducible experiments. Statistical randomness claims do not apply to
//! them.
//!
//! The [`SplitMix64`] generator supports reproducible seeded draws for
//! synthetic controls. It is a small integer-mixing construction chosen for
//! portability and determinism, not a statistical-quality random number
//! library and not cryptographically secure.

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

/// Splits aligned `(target history, source history, next)` triples from a
/// pair of equal-length series, where each history is a slice of
/// `history_len` symbols ending immediately before the next target symbol.
///
/// With `n` samples per series and history length `k` there are `n - k`
/// triples. The next symbol sits at target index `t`, with `t` running from
/// `k` to `n - 1`; both histories cover indices `t - k` to `t - 1` of their
/// series. The ends are used without wraparound.
///
/// This is the alignment behind
/// [`transfer_entropy`](crate::transfer_entropy):
/// `I(next; source history | target history)` is the finite-history
/// transfer entropy from the source to the target.
///
/// # Examples
///
/// ```
/// use entropymesh_core::sequences::history_triples;
///
/// let (target_histories, source_histories, nexts) =
///     history_triples(&[0u8, 1, 0], &[1u8, 1, 0], 1);
/// assert_eq!(target_histories, vec![&[0u8][..], &[1u8][..]]);
/// assert_eq!(source_histories, vec![&[1u8][..], &[1u8][..]]);
/// assert_eq!(nexts, vec![1u8, 0]);
/// ```
///
/// # Panics
///
/// Panics if `history_len` is zero, the series have different lengths, or
/// the series are not longer than the history.
pub fn history_triples<'a, S: Copy, T: Copy>(
    target: &'a [S],
    source: &'a [T],
    history_len: usize,
) -> (Vec<&'a [S]>, Vec<&'a [T]>, Vec<S>) {
    assert!(history_len >= 1, "history length must be at least one");
    assert!(
        target.len() == source.len(),
        "target and source must have equal lengths"
    );
    assert!(
        target.len() > history_len,
        "series must be longer than the history"
    );
    let count = target.len() - history_len;
    let mut target_histories = Vec::with_capacity(count);
    let mut source_histories = Vec::with_capacity(count);
    let mut nexts = Vec::with_capacity(count);
    for end in history_len..target.len() {
        target_histories.push(&target[end - history_len..end]);
        source_histories.push(&source[end - history_len..end]);
        nexts.push(target[end]);
    }
    (target_histories, source_histories, nexts)
}

/// A seeded splitmix64 generator for reproducible synthetic sequences.
///
/// The same seed produces the same draw sequence on every platform and run.
/// The algorithm is the fixed-increment form of the SplittableRandom
/// generator presented by G. L. Steele Jr., D. Lea, and C. H. Flood,
/// "Fast splittable pseudorandom number generators", in Proceedings of
/// OOPSLA 2014, 453-472 (2014), codified as splitmix64 in Vigna's
/// public-domain reference implementation.
///
/// # Examples
///
/// ```
/// use entropymesh_core::sequences::SplitMix64;
///
/// let mut first = SplitMix64::new(7);
/// let mut second = SplitMix64::new(7);
/// assert_eq!(first.next_u64(), second.next_u64());
/// ```
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a generator from an arbitrary 64-bit seed.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Returns the next mixed 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = self.state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    /// Returns a coin flip that succeeds with `probability`, which must lie
    /// in `[0, 1]`.
    ///
    /// # Panics
    ///
    /// Panics if `probability` is outside `[0, 1]`.
    pub fn bernoulli(&mut self, probability: f64) -> bool {
        assert!(
            (0.0..=1.0).contains(&probability),
            "probability must be between zero and one"
        );
        let draw = (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
        draw < probability
    }
}

/// Draws a seeded delayed-driver control pair `(source, target)`.
///
/// The source is a sequence of independent fair bits. The target lags the
/// source one step behind through an exclusive-or with independent
/// Bernoulli noise at `noise_probability`:
/// `target[t + 1] = source[t] XOR noise[t]`, with a fair `target[0]`.
///
/// At history length one the population forward transfer entropy from the
/// source to the target is `1 - h2(noise_probability)` bits, where `h2` is
/// the binary entropy function, and the reverse direction is zero. Finite
/// estimates fluctuate around these values, and the plug-in estimator is
/// biased at short lengths.
///
/// # Examples
///
/// ```
/// use entropymesh_core::sequences::delayed_xor_driver;
///
/// let (source, target) = delayed_xor_driver(8, 0.25, 42);
/// assert_eq!(source.len(), 8);
/// assert_eq!(target.len(), 8);
/// ```
///
/// # Panics
///
/// Panics if `length` is zero or `noise_probability` is outside `[0, 1]`.
pub fn delayed_xor_driver(length: usize, noise_probability: f64, seed: u64) -> (Vec<u8>, Vec<u8>) {
    assert!(length >= 1, "length must be at least one");
    assert!(
        (0.0..=1.0).contains(&noise_probability),
        "noise probability must be between zero and one"
    );
    let mut rng = SplitMix64::new(seed);
    let source: Vec<u8> = (0..length).map(|_| rng.next_u64() as u8 & 1).collect();
    let mut target = Vec::with_capacity(length);
    target.push(rng.next_u64() as u8 & 1);
    for &symbol in &source[..length - 1] {
        let noise = u8::from(rng.bernoulli(noise_probability));
        target.push(symbol ^ noise);
    }
    (source, target)
}

/// Draws a seeded linear coupling pair `(source, target)`.
///
/// The source is a sequence of independent fair ±1 levels. The target
/// follows a first-order autoregressive process with exogenous input,
/// `X_{t+1} = alpha * X_t + beta * Y_t + delta * N_t`, where `Y_t` is the
/// source level of the same round and `N_t` is an independent fair ±1
/// innovation. The target starts at zero; that initial transient decays
/// geometrically for `|alpha| < 1`.
///
/// Because the source and the innovation are independent of the target's
/// past, the best one-step predictor from the target's own history alone
/// is `alpha * X_t` with residual variance `beta^2 + delta^2` for these
/// unit-variance drives. A predictor that also sees the neighbour's
/// contemporaneous level can represent `alpha * X_t + beta * Y_t` exactly
/// and leaves residual variance `delta^2`. The population residual
/// variance ratio of neighbour-augmented over local prediction is
/// therefore `delta^2 / (beta^2 + delta^2)`.
///
/// # Examples
///
/// ```
/// use entropymesh_core::sequences::arx1_driver;
///
/// let (source, target) = arx1_driver(8, 0.5, 1.0, 1.0, 42);
/// assert_eq!(source.len(), 8);
/// assert_eq!(target.len(), 8);
/// assert_eq!(target[0], 0.0);
/// ```
///
/// # Panics
///
/// Panics if `length` is zero or a model parameter is not finite.
/// Stationarity additionally requires `|alpha| < 1`. Choosing a
/// nonstationary parameterization is the caller's responsibility.
pub fn arx1_driver(
    length: usize,
    alpha: f64,
    beta: f64,
    delta: f64,
    seed: u64,
) -> (Vec<f64>, Vec<f64>) {
    assert!(length >= 1, "length must be at least one");
    assert!(
        alpha.is_finite() && beta.is_finite() && delta.is_finite(),
        "model parameters must be finite"
    );
    let mut rng = SplitMix64::new(seed);
    let level = |rng: &mut SplitMix64| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
    let source: Vec<f64> = (0..length).map(|_| level(&mut rng)).collect();
    let mut target = Vec::with_capacity(length);
    let mut state = 0.0;
    target.push(state);
    for &source_sample in &source[..length - 1] {
        state = alpha * state + beta * source_sample + delta * level(&mut rng);
        target.push(state);
    }
    (source, target)
}
