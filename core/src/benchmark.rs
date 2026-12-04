//! Host reference loop for communication-distortion measurements.
//!
//! [`run_policy`] pairs the sender-side [`Reporter`] with the receiver-side
//! [`reconstruct`] on one matched observation stream. The returned
//! [`PolicyRun`] ties the transmitted subset to its synchronized
//! reconstruction, so traffic and distortion figures come from one execution.
//! [`reconstruction_metrics`] summarizes the reconstruction error against
//! the original samples.
//!
//! A transmission here is a reporter decision, not a sent packet. Traffic
//! figures derived from this module are simulated.

use alloc::vec::Vec;

use libm::sqrt;

use crate::{
    checked_pair_len,
    observations::Observation,
    reporting::{reconstruct, Reporter, ReportPolicy},
    CoreError,
};

/// Sender and receiver output produced by one [`run_policy`] execution.
#[derive(Debug, Clone, PartialEq)]
pub struct PolicyRun {
    /// Observations the policy decided to transmit, in stream order.
    pub transmitted: Vec<Observation>,
    /// Receiver-side reconstruction with one observation per stream position.
    pub reconstruction: Vec<Observation>,
}

/// Runs `policy` over `observations` and reconstructs the stream from the
/// transmitted subset alone.
///
/// A fresh [`Reporter`] decides on every observation, and each accepted
/// transmission is recorded. [`reconstruct`] then rebuilds the full stream
/// from the recorded subset alone, so the receiver sees exactly the data the
/// sender released.
///
/// # Examples
///
/// ```
/// use entropymesh_core::{
///     benchmark::run_policy,
///     observations::Observation,
///     reporting::ReportPolicy,
/// };
///
/// let observations: Vec<Observation> = (0..6u64)
///     .map(|index| Observation {
///         index,
///         sample: f64::from(index as u8),
///     })
///     .collect();
/// let run = run_policy(&ReportPolicy::Periodic { period: 3 }, &observations).unwrap();
/// let indices: Vec<u64> = run.transmitted.iter().map(|o| o.index).collect();
/// assert_eq!(indices, [0, 3]);
/// assert_eq!(run.reconstruction.len(), 6);
/// ```
///
/// # Errors
///
/// Returns the errors of [`Reporter::new`], [`Reporter::consider`] and
/// [`reconstruct`]. An empty stream therefore yields
/// [`CoreError::EmptyInput`], because a stream without transmissions cannot
/// be reconstructed.
pub fn run_policy(
    policy: &ReportPolicy,
    observations: &[Observation],
) -> Result<PolicyRun, CoreError> {
    let mut reporter = Reporter::new(policy.clone())?;
    let mut transmitted = Vec::with_capacity(observations.len());
    for observation in observations {
        if reporter.consider(observation)? {
            transmitted.push(*observation);
        }
    }
    let reconstruction = reconstruct(&transmitted, observations.len(), policy)?;
    Ok(PolicyRun {
        transmitted,
        reconstruction,
    })
}

/// Reconstruction error summary over aligned sample slices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReconstructionMetrics {
    /// Average of `|actual - reconstructed|` over all positions.
    pub mean_absolute_error: f64,
    /// Square root of the average squared error over all positions.
    pub root_mean_square_error: f64,
    /// Largest absolute error over all positions.
    pub max_absolute_error: f64,
}

/// Measures the reconstruction error of `reconstructed` against `actual`,
/// position by position.
///
/// # Examples
///
/// ```
/// use entropymesh_core::benchmark::reconstruction_metrics;
///
/// let metrics = reconstruction_metrics(&[0.0, 1.0, 3.0], &[0.0, 0.0, 4.0]).unwrap();
/// assert!((metrics.mean_absolute_error - 2.0 / 3.0).abs() < 1e-12);
/// assert_eq!(metrics.max_absolute_error, 1.0);
/// ```
///
/// # Errors
///
/// Returns [`CoreError::EmptyInput`] for empty slices,
/// [`CoreError::LengthMismatch`] for unequal lengths, and
/// [`CoreError::NonFiniteSample`] if either slice contains a non-finite
/// value.
pub fn reconstruction_metrics(
    actual: &[f64],
    reconstructed: &[f64],
) -> Result<ReconstructionMetrics, CoreError> {
    checked_pair_len(actual.len(), reconstructed.len())?;
    let mut absolute = 0.0;
    let mut squared = 0.0;
    let mut max = 0.0;
    for (&a, &r) in actual.iter().zip(reconstructed.iter()) {
        if !a.is_finite() {
            return Err(CoreError::NonFiniteSample { value: a });
        }
        if !r.is_finite() {
            return Err(CoreError::NonFiniteSample { value: r });
        }
        let error = a - r;
        let magnitude = error.abs();
        absolute += magnitude;
        squared += error * error;
        if magnitude > max {
            max = magnitude;
        }
    }
    let count = actual.len() as f64;
    Ok(ReconstructionMetrics {
        mean_absolute_error: absolute / count,
        root_mean_square_error: sqrt(squared / count),
        max_absolute_error: max,
    })
}
