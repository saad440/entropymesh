//! Discrete information-theoretic estimators used by EntropyMesh.
//!
//! All quantities are plug-in estimates computed from observed symbol counts
//! and reported in bits (logarithm base 2). The code is platform-independent:
//! it is exercised by host tests and experiments, and depends only on
//! [`alloc`] collections and the pure-Rust [`libm`] math functions, so it can
//! also be linked into the embedded firmware when an on-device estimator is
//! needed. The [`sequences`] module supplies deterministic control sequences
//! and history alignment for reproducible experiments, the [`observations`]
//! module quantizes raw samples into explicitly indexed records, the
//! [`predictor`] module provides a causal adaptive one-step predictor,
//! the [`reporting`] module defines transmit/skip policies with
//! synchronized replay semantics, and the [`benchmark`] module runs a
//! policy over a stream and measures the reconstruction distortion.
//!
//! # Background
//!
//! The estimators follow the information-theoretic view of complexity,
//! self-organization and emergence described by Prokopenko, Boschetti and
//! Ryan in *An Information-Theoretic Primer on Complexity,
//! Self-Organization, and Emergence*, Complexity 15(1), 11–28 (2009).
//! The term active information storage follows Lizier, Prokopenko and Zomaya,
//! *Local measures of information storage in complex distributed computation*,
//! Information Sciences 208, 39–54 (2012).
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
pub mod predictor;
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
    /// A predictor was configured with an order below one.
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
                write!(f, "predictor order must be at least one, got {order}")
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
