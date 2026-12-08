//! Discrete information-theoretic estimators used by EntropyMesh.
//!
//! All quantities are plug-in estimates computed from observed symbol counts
//! and reported in bits (logarithm base 2). Alongside the marginal and joint
//! measures, the library provides conditional mutual information and
//! finite-history transfer entropy, which apply the same count logic over
//! aligned histories. The code is platform-independent:
//! it is exercised by host tests and experiments, and depends only on
//! [`alloc`] collections and the pure-Rust [`libm`] math functions, so it can
//! also be linked into the embedded firmware when an on-device estimator is
//! needed. The [`sequences`] module supplies deterministic control sequences
//! and history alignment for reproducible experiments, the [`observations`]
//! module quantizes raw samples into explicitly indexed records, the
//! [`predictor`] module provides causal adaptive one-step predictors, for
//! a single series and for a target series with an aligned neighbour series,
//! the [`reporting`] module defines transmit/skip policies with
//! synchronized replay semantics, the [`packets`] module defines
//! transport-independent wire frames together with their receiver-side
//! acceptance rules, the [`receiver`] module turns those frames into an
//! online reconstruction, and the [`benchmark`] module runs a policy
//! over a stream and measures the reconstruction distortion.
//!
//! # Background
//!
//! The estimators follow the information-theoretic view of complexity,
//! self-organization and emergence described by M. Prokopenko,
//! F. Boschetti, and A. J. Ryan, "An Information-Theoretic Primer on
//! Complexity, Self-Organization, and Emergence", Complexity 15, 11–28
//! (2009). The term active information storage follows J. T. Lizier,
//! M. Prokopenko, and A. Y. Zomaya, "Local Measures of Information Storage
//! in Complex Distributed Computation", Information Sciences 208, 39–54 (2012).
//!
//! # Conventions
//!
//! - Empty input is rejected with an error rather than returning a
//!   fabricated zero.
//! - Paired inputs must have equal length.
//! - Floating-point inputs and configuration parameters must be finite;
//!   violations are rejected rather than propagated.
//! - Outcomes with zero counts contribute nothing (`0 log 0` terms are
//!   skipped by convention).
//! - Sums that are mathematically nonnegative can come out slightly negative
//!   because of floating-point roundoff. Values within [`EPSILON`] of zero
//!   are reported as exactly zero; larger negative values indicate a genuine
//!   problem and are returned as [`CoreError::NegativeInformation`] instead
//!   of being hidden.
//!
//! Count tables use [`BTreeMap`], which keeps iteration order deterministic:
//! results are reproducible bit-for-bit for identical inputs.

#![no_std]

extern crate alloc;

pub mod benchmark;
pub mod observations;
pub mod packets;
pub mod predictor;
pub mod receiver;
pub mod reporting;
pub mod sequences;

use alloc::collections::BTreeMap;
use core::fmt;
use libm::log2;

/// Largest negative magnitude treated as summation roundoff rather than an error.
const EPSILON: f64 = 1e-9;

/// Error conditions reported by the library.
#[derive(Debug, Clone, PartialEq)]
pub enum CoreError {
    /// An input sequence was empty.
    EmptyInput,
    /// Paired input sequences had different lengths.
    LengthMismatch {
        /// Length of the first sequence.
        x_len: usize,
        /// Length of the second sequence.
        y_len: usize,
    },
    /// A mathematically nonnegative quantity evaluated substantially below
    /// zero, which indicates a numerical or logic fault.
    NegativeInformation {
        /// The offending value.
        value: f64,
    },
    /// A predictor or transfer-entropy history was configured with an order
    /// below one.
    InvalidOrder {
        /// The rejected order.
        order: usize,
    },
    /// A numeric configuration parameter was not finite or not positive.
    InvalidParameter {
        /// Name of the rejected parameter.
        name: &'static str,
        /// The rejected value.
        value: f64,
    },
    /// A learning rate was outside `(0, 2)`.
    InvalidLearningRate {
        /// The rejected value.
        value: f64,
    },
    /// An input sample or value was not a finite number.
    NonFiniteSample {
        /// The offending value.
        value: f64,
    },
    /// A reporting period was configured below one.
    InvalidPeriod {
        /// The rejected period.
        period: usize,
    },
    /// A transmitted observation index was not zero-started, strictly
    /// increasing, or within the stream.
    InvalidIndex {
        /// The offending index.
        index: u64,
        /// The declared stream length.
        stream_len: usize,
    },
    /// A frame buffer did not have the exact encoded frame length.
    InvalidFrameLength {
        /// The length a frame buffer must have.
        expected: usize,
        /// The length of the rejected buffer.
        actual: usize,
    },
    /// A frame did not start with the protocol magic bytes.
    UnknownFrameMagic {
        /// The rejected leading bytes.
        magic: [u8; 2],
    },
    /// A frame declared a protocol version this library does not implement.
    UnknownProtocolVersion {
        /// The rejected version byte.
        version: u8,
    },
    /// A frame declared an unknown frame kind byte.
    UnknownFrameKind {
        /// The rejected kind byte.
        kind: u8,
    },
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoreError::EmptyInput => f.write_str("input sequence is empty"),
            CoreError::LengthMismatch { x_len, y_len } => {
                write!(f, "paired inputs have different lengths: {x_len} and {y_len}")
            }
            CoreError::NegativeInformation { value } => {
                write!(f, "nonnegative quantity evaluated to {value}")
            }
            CoreError::InvalidOrder { order } => {
                write!(
                    f,
                    "predictor or history order must be at least one, got {order}"
                )
            }
            CoreError::InvalidParameter { name, value } => {
                write!(f, "parameter {name} must be finite and positive, got {value}")
            }
            CoreError::InvalidLearningRate { value } => {
                write!(
                    f,
                    "learning rate must be finite and strictly between 0 and 2, got {value}"
                )
            }
            CoreError::NonFiniteSample { value } => {
                write!(f, "sample must be finite, got {value}")
            }
            CoreError::InvalidPeriod { period } => {
                write!(f, "reporting period must be at least one, got {period}")
            }
            CoreError::InvalidIndex { index, stream_len } => {
                write!(
                    f,
                    "transmitted index {index} is invalid for a stream of length {stream_len}"
                )
            }
            CoreError::InvalidFrameLength { expected, actual } => {
                write!(f, "frame buffer must hold exactly {expected} bytes, got {actual}")
            }
            CoreError::UnknownFrameMagic { magic } => {
                write!(f, "frame magic bytes {:02x?} are not recognized", magic)
            }
            CoreError::UnknownProtocolVersion { version } => {
                write!(f, "frame declares unsupported protocol version {version}")
            }
            CoreError::UnknownFrameKind { kind } => {
                write!(f, "frame declares unknown kind byte {kind}")
            }
        }
    }
}

impl core::error::Error for CoreError {}

/// Counts occurrences of each symbol in deterministic order.
fn counts<K: Ord>(items: impl IntoIterator<Item = K>) -> BTreeMap<K, usize> {
    let mut table = BTreeMap::new();
    for key in items {
        *table.entry(key).or_insert(0) += 1;
    }
    table
}

/// Rejects empty input before any probability is formed.
fn checked_length(len: usize) -> Result<usize, CoreError> {
    if len == 0 {
        Err(CoreError::EmptyInput)
    } else {
        Ok(len)
    }
}

/// Rejects empty or differently sized paired inputs.
fn checked_pair_len(x_len: usize, y_len: usize) -> Result<usize, CoreError> {
    if x_len != y_len {
        return Err(CoreError::LengthMismatch { x_len, y_len });
    }
    checked_length(x_len)
}

/// Rejects empty or differently sized triple inputs.
fn checked_triple_len(x_len: usize, y_len: usize, z_len: usize) -> Result<usize, CoreError> {
    if x_len != y_len {
        return Err(CoreError::LengthMismatch { x_len, y_len });
    }
    if x_len != z_len {
        return Err(CoreError::LengthMismatch { x_len, y_len: z_len });
    }
    checked_length(x_len)
}

/// Plug-in entropy in bits from symbol counts over `total` observations.
/// Zero-count outcomes contribute nothing by convention.
fn entropy_bits(total: usize, symbol_counts: impl IntoIterator<Item = usize>) -> f64 {
    symbol_counts
        .into_iter()
        .filter(|&count| count > 0)
        .map(|count| {
            let p = count as f64 / total as f64;
            -p * log2(p)
        })
        .sum()
}

/// Reports nonnegative results, absorbing roundoff-level negatives as zero.
fn nonnegative(value: f64) -> Result<f64, CoreError> {
    if value >= 0.0 {
        Ok(value)
    } else if value >= -EPSILON {
        Ok(0.0)
    } else {
        Err(CoreError::NegativeInformation { value })
    }
}

/// Shannon entropy `H(X)` of a discrete sample sequence, in bits.
///
/// # Examples
///
/// ```
/// use entropymesh_core::entropy;
///
/// // Two equally frequent symbols carry one bit per observation.
/// assert_eq!(entropy(&[0, 0, 1, 1]).unwrap(), 1.0);
///
/// // A constant sequence carries none.
/// assert_eq!(entropy(&[3, 3]).unwrap(), 0.0);
/// ```
///
/// # Errors
///
/// Returns [`CoreError::EmptyInput`] if `samples` is empty.
pub fn entropy<S: Ord>(samples: &[S]) -> Result<f64, CoreError> {
    let total = checked_length(samples.len())?;
    let table = counts(samples.iter());
    Ok(entropy_bits(total, table.into_values()))
}

/// Joint entropy `H(X, Y)` of two aligned sample sequences, in bits.
///
/// # Errors
///
/// Returns [`CoreError::EmptyInput`] if the inputs are empty or
/// [`CoreError::LengthMismatch`] if their lengths differ.
pub fn joint_entropy<S: Ord, T: Ord>(x: &[S], y: &[T]) -> Result<f64, CoreError> {
    let total = checked_pair_len(x.len(), y.len())?;
    let table = counts(x.iter().zip(y.iter()));
    Ok(entropy_bits(total, table.into_values()))
}

/// Conditional entropy `H(X | Y) = H(X, Y) - H(Y)`, in bits, where `x` is the
/// conditioned variable.
///
/// # Errors
///
/// Returns [`CoreError::EmptyInput`] if the inputs are empty or
/// [`CoreError::LengthMismatch`] if their lengths differ.
pub fn conditional_entropy<S: Ord, T: Ord>(x: &[S], y: &[T]) -> Result<f64, CoreError> {
    let h_xy = joint_entropy(x, y)?;
    let h_y = entropy(y)?;
    nonnegative(h_xy - h_y)
}

/// Mutual information `I(X; Y)`, in bits, computed directly from joint
/// counts: `I(X;Y) = sum over x,y of p(x,y) log2 [ p(x,y) / (p(x) p(y)) ]`.
///
/// The estimator is symmetric and returns zero for independent samples.
///
/// # Errors
///
/// Returns [`CoreError::EmptyInput`] if the inputs are empty or
/// [`CoreError::LengthMismatch`] if their lengths differ.
pub fn mutual_information<S: Ord, T: Ord>(x: &[S], y: &[T]) -> Result<f64, CoreError> {
    let total = checked_pair_len(x.len(), y.len())?;
    let n = total as f64;
    let mut joint: BTreeMap<(&S, &T), usize> = BTreeMap::new();
    let mut marginal_x: BTreeMap<&S, usize> = BTreeMap::new();
    let mut marginal_y: BTreeMap<&T, usize> = BTreeMap::new();
    for (sx, sy) in x.iter().zip(y.iter()) {
        *joint.entry((sx, sy)).or_insert(0) += 1;
        *marginal_x.entry(sx).or_insert(0) += 1;
        *marginal_y.entry(sy).or_insert(0) += 1;
    }
    let mut mi = 0.0;
    for (&(sx, sy), &count) in &joint {
        let p_xy = count as f64 / n;
        let p_x = marginal_x[sx] as f64 / n;
        let p_y = marginal_y[sy] as f64 / n;
        mi += p_xy * log2(p_xy / (p_x * p_y));
    }
    nonnegative(mi)
}

/// Conditional mutual information `I(X; Y | Z) = H(X | Z) - H(X | Y, Z)`,
/// in bits, computed directly from joint counts:
/// `I(X;Y|Z) = sum over x,y,z of p(x,y,z) log2 [ p(x,y,z) p(z) / (p(x,z) p(y,z)) ]`.
///
/// Conditioning can create, concentrate or destroy association. The result
/// is therefore generally not bounded by the unconditional
/// [`mutual_information`] of the same pair.
///
/// # Examples
///
/// ```
/// use entropymesh_core::{conditional_mutual_information, mutual_information};
///
/// // Independent fair bits A and B, with C = A XOR B. Unconditionally the
/// // bits share nothing; given C, each bit determines the other.
/// let a = [0u8, 0, 1, 1];
/// let b = [0u8, 1, 0, 1];
/// let c = [0u8, 1, 1, 0];
/// assert_eq!(mutual_information(&a, &b).unwrap(), 0.0);
/// assert_eq!(conditional_mutual_information(&a, &b, &c).unwrap(), 1.0);
/// ```
///
/// # Errors
///
/// Returns [`CoreError::EmptyInput`] if any input is empty or
/// [`CoreError::LengthMismatch`] if their lengths differ.
pub fn conditional_mutual_information<S: Ord, T: Ord, U: Ord>(
    x: &[S],
    y: &[T],
    z: &[U],
) -> Result<f64, CoreError> {
    let total = checked_triple_len(x.len(), y.len(), z.len())?;
    let n = total as f64;
    let mut joint_xyz: BTreeMap<(&S, &T, &U), usize> = BTreeMap::new();
    let mut joint_xz: BTreeMap<(&S, &U), usize> = BTreeMap::new();
    let mut joint_yz: BTreeMap<(&T, &U), usize> = BTreeMap::new();
    let mut marginal_z: BTreeMap<&U, usize> = BTreeMap::new();
    for ((sx, sy), sz) in x.iter().zip(y.iter()).zip(z.iter()) {
        *joint_xyz.entry((sx, sy, sz)).or_insert(0) += 1;
        *joint_xz.entry((sx, sz)).or_insert(0) += 1;
        *joint_yz.entry((sy, sz)).or_insert(0) += 1;
        *marginal_z.entry(sz).or_insert(0) += 1;
    }
    let mut cmi = 0.0;
    for (&(sx, sy, sz), &count) in &joint_xyz {
        let p_xyz = count as f64 / n;
        let p_xz = joint_xz[&(sx, sz)] as f64 / n;
        let p_yz = joint_yz[&(sy, sz)] as f64 / n;
        let p_z = marginal_z[sz] as f64 / n;
        cmi += p_xyz * log2(p_xyz * p_z / (p_xz * p_yz));
    }
    nonnegative(cmi)
}

/// Finite-history transfer entropy from `source` to `target`, in bits:
///
/// `TE_{Y -> X}^{(k)} = I(X_{t+1}; Y_t^{(k)} | X_t^{(k)})`
///
/// computed as the conditional mutual information between the next target
/// symbol, the equally long source history and the target history. With `n`
/// samples per series and history length `k`, the estimate uses the `n - k`
/// positions where both complete histories and the next symbol exist,
/// without wraparound.
///
/// The estimate is directional: swapping the series measures the opposite
/// direction and generally differs. It measures statistical association
/// over the aligned samples, not proof of physical causation, and it is
/// distinct from time-lagged pairwise [`mutual_information`], which does
/// not condition on the target's own history.
///
/// # Examples
///
/// ```
/// use entropymesh_core::transfer_entropy;
///
/// // The target repeats the source delayed by one step, with an arbitrary
/// // start. At history one the source's present symbol determines the
/// // target's next symbol beyond the target's own history.
/// let source = [0u8, 0, 1, 1, 0, 0, 1, 1, 0];
/// let target = [1u8, 0, 0, 1, 1, 0, 0, 1, 1];
/// assert_eq!(transfer_entropy(&target, &source, 1).unwrap(), 1.0);
/// ```
///
/// # Errors
///
/// Returns [`CoreError::InvalidOrder`] if `history_len` is zero,
/// [`CoreError::LengthMismatch`] if the series have different lengths, and
/// [`CoreError::EmptyInput`] if either series is empty or no aligned
/// samples remain (the series are not longer than the history).
pub fn transfer_entropy<S: Ord + Copy, T: Ord + Copy>(
    target: &[S],
    source: &[T],
    history_len: usize,
) -> Result<f64, CoreError> {
    if history_len == 0 {
        return Err(CoreError::InvalidOrder { order: 0 });
    }
    checked_pair_len(target.len(), source.len())?;
    if target.len() <= history_len {
        return Err(CoreError::EmptyInput);
    }
    let (target_histories, source_histories, nexts) =
        sequences::history_triples(target, source, history_len);
    conditional_mutual_information(&nexts, &source_histories, &target_histories)
}
