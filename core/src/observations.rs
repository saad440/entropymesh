//! Quantized observations with explicit indices.
//!
//! Sensors produce continuous values at successive instants. The reporting
//! and replay layers operate on a bounded lattice instead of raw values:
//! each sample is snapped to the nearest multiple of a fixed quantization
//! step, so independent implementations comparing the same input lattice
//! agree bit-for-bit on the stored records.
//!
//! Indices are explicit and start at zero. Timestamps are intentionally
//! absent. Sampling intervals belong to the reporting layer, not to the
//! record.

use alloc::vec::Vec;
use libm::round;

use crate::{checked_length, CoreError};

/// A single quantized observation with an explicit index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Observation {
    /// Position of the observation in its stream, starting at zero.
    pub index: u64,
    /// Quantized value, an exact multiple of the quantization step within
    /// floating-point representation.
    pub sample: f64,
}

/// Snaps `value` to the nearest multiple of `step`.
///
/// Halfway cases round away from zero. The quantized values are reproducible
/// bit-for-bit for identical inputs, which is what the replay comparisons in
/// later experiments rely on.
///
/// # Examples
///
/// ```
/// use entropymesh_core::observations::quantize;
///
/// assert_eq!(quantize(0.37, 0.25).unwrap(), 0.25);
/// // Halfway cases round away from zero.
/// assert_eq!(quantize(0.625, 0.25).unwrap(), 0.75);
/// assert_eq!(quantize(-0.3, 0.25).unwrap(), -0.25);
/// ```
///
/// # Errors
///
/// Returns [`CoreError::InvalidParameter`] if `step` is zero, negative or
/// not finite, and [`CoreError::NonFiniteSample`] if `value` is not finite.
pub fn quantize(value: f64, step: f64) -> Result<f64, CoreError> {
    checked_step(step)?;
    if !value.is_finite() {
        return Err(CoreError::NonFiniteSample { value });
    }
    Ok(round(value / step) * step)
}

/// Quantizes `samples` and pairs them with sequential indices starting at
/// zero.
///
/// # Examples
///
/// ```
/// use entropymesh_core::observations::{quantized_observations, Observation};
///
/// let observations = quantized_observations(&[0.3, 0.6], 0.25).unwrap();
/// assert_eq!(observations[0], Observation { index: 0, sample: 0.25 });
/// assert_eq!(observations[1], Observation { index: 1, sample: 0.5 });
/// ```
///
/// # Errors
///
/// Returns [`CoreError::EmptyInput`] if `samples` is empty, plus the errors
/// documented on [`quantize`].
pub fn quantized_observations(samples: &[f64], step: f64) -> Result<Vec<Observation>, CoreError> {
    checked_length(samples.len())?;
    let mut observations = Vec::with_capacity(samples.len());
    for (index, &value) in samples.iter().enumerate() {
        observations.push(Observation {
            index: index as u64,
            sample: quantize(value, step)?,
        });
    }
    Ok(observations)
}

/// Rejects a nonpositive or non-finite quantization step.
pub(crate) fn checked_step(step: f64) -> Result<(), CoreError> {
    if !step.is_finite() || step <= 0.0 {
        Err(CoreError::InvalidParameter {
            name: "quantization step",
            value: step,
        })
    } else {
        Ok(())
    }
}
