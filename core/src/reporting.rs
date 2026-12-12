//! Reporting policies deciding which observations to transmit.
//!
//! A policy is the sender-side rule that turns a stream of quantized
//! observations into a subset of transmissions. The matching receiver-side
//! semantics are fixed and deterministic. Given only the transmitted
//! subset and the policy, [`reconstruct`] rebuilds an estimate for every
//! stream position. This is the synchronized replay contract the
//! communication-distortion experiments build on.
//!
//! - [`ReportPolicy::Periodic`] transmits on a fixed schedule and the
//!   receiver holds the last transmitted sample.
//! - [`ReportPolicy::SendOnDelta`] transmits when the value moves beyond a
//!   tolerance and the receiver again holds the last transmitted sample.
//! - [`ReportPolicy::Predictive`] is closed-loop predictive reporting in
//!   the adaptive-DPCM style: sender and receiver run identical
//!   [`LmsPredictor`] twins, transmissions happen only when the prediction
//!   error strictly exceeds the tolerance, and the receiver reconstructs
//!   skipped positions from its own predictions.

use alloc::vec::Vec;

use crate::{
    checked_length,
    observations::Observation,
    predictor::LmsPredictor,
    CoreError,
};

/// The reporting policy configuration for a stream of observations.
#[derive(Debug, Clone, PartialEq)]
pub enum ReportPolicy {
    /// Transmit the first observation and every `period`-th one after it.
    Periodic {
        /// Schedule step, at least one.
        period: usize,
    },
    /// Transmit when the change from the last transmitted sample strictly
    /// exceeds `tolerance`. The first observation is always transmitted.
    SendOnDelta {
        /// Transmission threshold, finite and positive.
        tolerance: f64,
    },
    /// Closed-loop predictive reporting with embedded LMS twins.
    ///
    /// Both sides construct their predictor with the same `order` and
    /// `learning_rate`; because a fresh predictor starts at zero weights
    /// and a zero window, the twins are identical by construction. On a
    /// skipped observation both advance with the prediction, on a
    /// transmitted one both absorb the actual sample.
    Predictive {
        /// Twin predictor order, at least one.
        order: usize,
        /// Twin predictor learning rate, finite and positive.
        learning_rate: f64,
        /// Transmission threshold on the prediction error, finite and
        /// positive.
        tolerance: f64,
    },
}

/// Sender-side state for one reporting policy over one stream.
#[derive(Debug, Clone)]
pub struct Reporter {
    policy: ReportPolicy,
    considered: u64,
    transmitted: u64,
    last_transmitted: f64,
    predictor: Option<LmsPredictor>,
}

impl Reporter {
    /// Creates a sender-side reporter for `policy`.
    ///
    /// # Examples
    ///
    /// ```
    /// use entropymesh_core::reporting::{Reporter, ReportPolicy};
    ///
    /// let reporter = Reporter::new(ReportPolicy::Periodic { period: 4 }).unwrap();
    /// assert_eq!(reporter.transmitted(), 0);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidPeriod`] for a zero period,
    /// [`CoreError::InvalidLearningRate`] for a learning rate outside
    /// `(0, 2)`, [`CoreError::InvalidParameter`] for a non-finite or
    /// non-positive tolerance, and [`CoreError::InvalidOrder`] for a
    /// zero-order predictive twin.
    pub fn new(policy: ReportPolicy) -> Result<Self, CoreError> {
        checked_policy(&policy)?;
        let predictor = match &policy {
            ReportPolicy::Periodic { .. } => None,
            ReportPolicy::SendOnDelta { .. } => None,
            ReportPolicy::Predictive {
                order, learning_rate, ..
            } => Some(LmsPredictor::new(*order, *learning_rate)?),
        };
        Ok(Self {
            policy,
            considered: 0,
            transmitted: 0,
            last_transmitted: 0.0,
            predictor,
        })
    }

    /// Decides whether to transmit `observation` and advances the
    /// sender-side state.
    ///
    /// Returns `true` for transmit. Under the predictive policy a skip
    /// advances the embedded predictor with its own prediction, keeping it
    /// on exactly the same trajectory as the receiver twin. A transmission
    /// advances it with the actual sample.
    ///
    /// # Examples
    ///
    /// ```
    /// use entropymesh_core::observations::Observation;
    /// use entropymesh_core::reporting::{Reporter, ReportPolicy};
    ///
    /// let mut reporter = Reporter::new(ReportPolicy::Periodic { period: 2 }).unwrap();
    /// let first = Observation { index: 0, sample: 1.0 };
    /// let second = Observation { index: 1, sample: 5.0 };
    /// assert!(reporter.consider(&first).unwrap());
    /// assert!(!reporter.consider(&second).unwrap());
    /// assert_eq!(reporter.transmitted(), 1);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::NonFiniteSample`] if the sample is not finite.
    /// The reporter is left unchanged in that case.
    pub fn consider(&mut self, observation: &Observation) -> Result<bool, CoreError> {
        let Reporter {
            policy,
            considered,
            transmitted,
            last_transmitted,
            predictor,
        } = self;
        let transmit = match policy {
            ReportPolicy::Periodic { period } => *considered % *period as u64 == 0,
            ReportPolicy::SendOnDelta { tolerance } => {
                *transmitted == 0
                    || (observation.sample - *last_transmitted).abs() > *tolerance
            }
            ReportPolicy::Predictive { tolerance, .. } => {
                let predictor = predictor.as_mut().expect("validated in new");
                let prediction = predictor.predict();
                let error = observation.sample - prediction;
                if *transmitted == 0 || error.abs() > *tolerance {
                    predictor.observe(observation.sample)?;
                    true
                } else {
                    // Keep the sender on the receiver twin's trajectory.
                    predictor.observe(prediction)?;
                    false
                }
            }
        };
        if transmit {
            *last_transmitted = observation.sample;
            *transmitted += 1;
        }
        *considered += 1;
        Ok(transmit)
    }

    /// Treats `observation` as transmitted regardless of the policy
    /// decision and advances the sender-side state.
    ///
    /// This is the sender-side half of a keyframe. A firmware that emits a
    /// resynchronization frame on a round the policy would have skipped
    /// still puts the actual sample on the wire, so the embedded predictor
    /// must absorb the actual sample here to stay on the receiver twin's
    /// trajectory: a skip under [`ReportPolicy::Predictive`] advances with
    /// the prediction, so feeding a keyframe's sample without this method
    /// would silently diverge the twins. The counters advance as for a
    /// transmission - the frame is on the wire, so it counts towards
    /// [`Reporter::transmitted`], which also satisfies the
    /// first-transmission rules keyed on that counter.
    ///
    /// Returns `true`: the round is treated as transmitted.
    ///
    /// # Examples
    ///
    /// ```
    /// use entropymesh_core::observations::Observation;
    /// use entropymesh_core::reporting::{Reporter, ReportPolicy};
    ///
    /// let mut reporter = Reporter::new(ReportPolicy::Predictive {
    ///     order: 2,
    ///     learning_rate: 0.5,
    ///     tolerance: 0.1,
    /// })
    /// .unwrap();
    /// let observation = Observation {
    ///     index: 0,
    ///     sample: 2.0,
    /// };
    /// assert!(reporter.consider_transmit(&observation).unwrap());
    /// assert_eq!(reporter.transmitted(), 1);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::NonFiniteSample`] if the sample is not finite,
    /// via the embedded predictor under the predictive policy. The
    /// reporter is left unchanged in that case.
    pub fn consider_transmit(&mut self, observation: &Observation) -> Result<bool, CoreError> {
        if let Some(predictor) = self.predictor.as_mut() {
            predictor.observe(observation.sample)?;
        }
        self.last_transmitted = observation.sample;
        self.transmitted += 1;
        self.considered += 1;
        Ok(true)
    }

    /// The configured policy.
    pub fn policy(&self) -> &ReportPolicy {
        &self.policy
    }

    /// Observations processed so far.
    pub fn considered(&self) -> u64 {
        self.considered
    }

    /// Transmissions decided so far.
    pub fn transmitted(&self) -> u64 {
        self.transmitted
    }

    /// The embedded predictor, present only under the predictive policy.
    pub fn predictor(&self) -> Option<&LmsPredictor> {
        self.predictor.as_ref()
    }
}

/// Reconstructs the full stream from the transmitted subset alone.
///
/// Returns one reconstructed [`Observation`] for every position
/// `0..stream_len`, in order. Periodic and send-on-delta streams are
/// reconstructed by holding the last transmitted sample. A predictive
/// stream is reconstructed by advancing a twin [`LmsPredictor`] built
/// from the policy parameters: transmitted samples update the twin, and
/// between transmissions the twin advances with its own prediction, which
/// is exactly what the sender-side reporter does on a skip.
///
/// The transmitted subset is taken as given; policy conformance is not
/// re-verified.
///
/// # Examples
///
/// ```
/// use entropymesh_core::observations::Observation;
/// use entropymesh_core::reporting::{reconstruct, ReportPolicy};
///
/// let transmitted = vec![
///     Observation { index: 0, sample: 1.0 },
///     Observation { index: 3, sample: 4.0 },
/// ];
/// let policy = ReportPolicy::Periodic { period: 3 };
/// let stream = reconstruct(&transmitted, 6, &policy).unwrap();
/// let samples: Vec<f64> = stream.iter().map(|o| o.sample).collect();
/// assert_eq!(samples, [1.0, 1.0, 1.0, 4.0, 4.0, 4.0]);
/// ```
///
/// # Errors
///
/// Returns [`CoreError::EmptyInput`] if `transmitted` is empty,
/// [`CoreError::InvalidIndex`] if the first transmitted index is not zero,
/// the indices are not strictly increasing, or an index is at or beyond
/// `stream_len`, [`CoreError::InvalidOrder`] or
/// [`CoreError::InvalidParameter`] for malformed predictive parameters,
/// and [`CoreError::NonFiniteSample`] for non-finite samples.
pub fn reconstruct(
    transmitted: &[Observation],
    stream_len: usize,
    policy: &ReportPolicy,
) -> Result<Vec<Observation>, CoreError> {
    checked_length(transmitted.len())?;
    let mut previous: Option<u64> = None;
    for observation in transmitted {
        let index = observation.index;
        let valid = index < stream_len as u64 && previous.map_or(index == 0, |last| index > last);
        if !valid {
            return Err(CoreError::InvalidIndex { index, stream_len });
        }
        previous = Some(index);
    }
    let mut reconstruction = Vec::with_capacity(stream_len);
    match policy {
        ReportPolicy::Periodic { .. } | ReportPolicy::SendOnDelta { .. } => {
            let mut next = 0;
            let mut last = transmitted[0].sample;
            for index in 0..stream_len as u64 {
                if next < transmitted.len() && transmitted[next].index == index {
                    last = transmitted[next].sample;
                    next += 1;
                }
                reconstruction.push(Observation { index, sample: last });
            }
        }
        ReportPolicy::Predictive {
            order,
            learning_rate,
            ..
        } => {
            let mut twin = LmsPredictor::new(*order, *learning_rate)?;
            let mut next = 0;
            for index in 0..stream_len as u64 {
                if next < transmitted.len() && transmitted[next].index == index {
                    twin.observe(transmitted[next].sample)?;
                    reconstruction.push(Observation {
                        index,
                        sample: transmitted[next].sample,
                    });
                    next += 1;
                } else {
                    let prediction = twin.predict();
                    twin.observe(prediction)?;
                    reconstruction.push(Observation {
                        index,
                        sample: prediction,
                    });
                }
            }
        }
    }
    Ok(reconstruction)
}

/// Validates a reporting policy without constructing sender state.
pub(crate) fn checked_policy(policy: &ReportPolicy) -> Result<(), CoreError> {
    match policy {
        ReportPolicy::Periodic { period } => {
            if *period == 0 {
                return Err(CoreError::InvalidPeriod { period: *period });
            }
            Ok(())
        }
        ReportPolicy::SendOnDelta { tolerance } => checked_tolerance(*tolerance),
        ReportPolicy::Predictive {
            order,
            learning_rate,
            tolerance,
        } => {
            checked_tolerance(*tolerance)?;
            LmsPredictor::new(*order, *learning_rate)?;
            Ok(())
        }
    }
}

/// Rejects a non-finite or non-positive reporting tolerance.
fn checked_tolerance(tolerance: f64) -> Result<(), CoreError> {
    if !tolerance.is_finite() || tolerance <= 0.0 {
        Err(CoreError::InvalidParameter {
            name: "tolerance",
            value: tolerance,
        })
    } else {
        Ok(())
    }
}
