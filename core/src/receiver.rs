//! Online receiver-side reconstruction from offered frames.
//!
//! The offline counterpart is [`reconstruct`](crate::reporting::reconstruct),
//! which rebuilds a whole stream from a transmitted subset in one pass.
//! This module is the incremental version for the live link: a
//! [`ReceiverFeed`] pairs a [`ReceiverSession`](crate::packets::ReceiverSession)
//! with the receiver half of the reporting semantics, so the firmware
//! hands it decoded frames and reads back the current reconstruction.
//!
//! Feeding a frame advances the twin once per skipped sequence number
//! with its own prediction before absorbing the received sample. That
//! replay exactly matches the sender twin for rounds the sender itself
//! only predicted through (policy suppression), so the twins stay
//! identical across suppression gaps; when a *transmitted* frame is lost
//! on air the sender has absorbed the actual sample where the receiver
//! replayed a prediction, and the twins diverge until the next
//! resynchronizing keyframe - the received reconstruction values stay
//! exact throughout, and the divergence window is bounded by the
//! sender's keyframe interval. A keyframe that resynchronizes an epoch
//! change resets the twin to its fresh state, matching the restarted
//! sender.
//!
//! The feed is deliberately silent about anything it has not received.
//! Before the first keyframe the reconstruction is [`None`].
//! [`reconstruction`](ReceiverFeed::reconstruction) keeps returning the
//! last accepted frame value while the twin quietly keeps pace.
//! A receiver listening to several streams holds one feed per
//! sender-channel pair and dispatches by `frame.sender` and
//! `frame.channel`. [`ReceiverMesh`](crate::packets::ReceiverMesh) remains
//! the session-only variant.

use crate::packets::{AcceptOutcome, Frame, ReceiverSession};
use crate::predictor::LmsPredictor;
use crate::reporting::{checked_policy, ReportPolicy};
use crate::{observations::Observation, CoreError};

/// Online reconstruction state for one configured stream: a sender id
/// and one of its channels.
///
/// # Examples
///
/// ```
/// use entropymesh_core::packets::Frame;
/// use entropymesh_core::receiver::ReceiverFeed;
/// use entropymesh_core::reporting::ReportPolicy;
///
/// const STEP: f64 = 0.05;
/// let policy = ReportPolicy::Predictive {
///     order: 2,
///     learning_rate: 0.5,
///     tolerance: 0.1,
/// };
/// let mut feed = ReceiverFeed::new(policy).unwrap();
/// feed.bind_stream(0x0001, 0);
///
/// // Nothing is known before the first keyframe.
/// assert!(feed.reconstruction().is_none());
///
/// // The first frame of an epoch is a keyframe carrying a full reading.
/// let keyframe = Frame::keyframe(0x0001, 0, 7, 0, 4);
/// let outcome = feed.offer(&keyframe, STEP).unwrap();
/// assert!(matches!(
///     outcome,
///     entropymesh_core::packets::AcceptOutcome::Accepted {
///         keyframe: true,
///         restart: false,
///         gap: 0,
///     }
/// ));
/// let reconstruction = feed.reconstruction().unwrap();
/// assert_eq!(reconstruction.index, 0);
/// assert_eq!(reconstruction.sample, keyframe.sample_value(STEP).unwrap());
/// ```
#[derive(Debug, Clone)]
pub struct ReceiverFeed {
    session: ReceiverSession,
    policy: ReportPolicy,
    twin: Option<LmsPredictor>,
    twin_order: usize,
    twin_learning_rate: f64,
    reconstruction: Option<Observation>,
}

impl ReceiverFeed {
    /// Creates a feed with the receiver half of `policy` and a fresh
    /// session for later use.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Reporter::new`](crate::reporting::Reporter::new)
    /// for a malformed policy.
    pub fn new(policy: ReportPolicy) -> Result<Self, CoreError> {
        checked_policy(&policy)?;
        let (twin, twin_order, twin_learning_rate) = match &policy {
            ReportPolicy::Predictive {
                order,
                learning_rate,
                ..
            } => (
                Some(LmsPredictor::new(*order, *learning_rate)?),
                *order,
                *learning_rate,
            ),
            _ => (None, 0, 0.0),
        };
        Ok(Self {
            session: ReceiverSession::new(0, 0),
            policy,
            twin,
            twin_order,
            twin_learning_rate,
            reconstruction: None,
        })
    }

    /// Binds the feed to one stream: `sender` on `channel`, replacing its
    /// session.
    ///
    /// The twin and reconstruction are left untouched; bind before the
    /// first keyframe so the fresh session cannot carry prior state.
    ///
    /// # Examples
    ///
    /// ```
    /// use entropymesh_core::receiver::ReceiverFeed;
    /// use entropymesh_core::reporting::ReportPolicy;
    ///
    /// let mut feed = ReceiverFeed::new(ReportPolicy::Periodic { period: 4 }).unwrap();
    /// feed.bind_stream(0x0001, 0);
    /// assert_eq!(feed.session().sender(), 0x0001);
    /// assert_eq!(feed.session().channel(), 0);
    /// ```
    pub fn bind_stream(&mut self, sender: u16, channel: u8) {
        self.session = ReceiverSession::new(sender, channel);
    }

    /// Presents a decoded frame and advances the reconstruction.
    ///
    /// The frame is first handed to the session; when it is accepted, the
    /// twin replays the sequence gap with its own predictions and then
    /// absorbs the received sample, and a resynchronizing keyframe resets
    /// the twin beforehand to match the restarted sender. Rejected frames
    /// change nothing.
    ///
    /// Returns the session's acceptance decision.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidParameter`] if `step` is zero, negative
    /// or not finite - the feed is left unchanged in that case - and
    /// propagates predictor errors, which cannot occur for a finite step.
    pub fn offer(&mut self, frame: &Frame, step: f64) -> Result<AcceptOutcome, CoreError> {
        let sample = frame.sample_value(step)?;
        let outcome = self.session.accept(frame);
        if let AcceptOutcome::Accepted { restart, gap, .. } = outcome {
            if restart && self.twin.is_some() {
                self.twin =
                    Some(LmsPredictor::new(self.twin_order, self.twin_learning_rate)?);
            }
            if let Some(twin) = self.twin.as_mut() {
                for _ in 0..gap {
                    let prediction = twin.predict();
                    twin.observe(prediction)?;
                }
                twin.observe(sample)?;
            }
            self.reconstruction = Some(Observation {
                index: frame.seq as u64,
                sample,
            });
        }
        Ok(outcome)
    }

    /// The reconstruction of the last accepted frame, `None` before the
    /// first keyframe. Its index is the frame's sequence number, i.e. the
    /// sender's stream index.
    pub fn reconstruction(&self) -> Option<Observation> {
        self.reconstruction
    }

    /// The twin's prediction for the next round, present only under the
    /// predictive policy. Diagnostics hook: while the twins agree, this
    /// equals the sender twin's next prediction.
    pub fn twin_prediction(&self) -> Option<f64> {
        self.twin.as_ref().map(LmsPredictor::predict)
    }

    /// The configured policy.
    pub fn policy(&self) -> &ReportPolicy {
        &self.policy
    }

    /// The session backing this feed: acceptance decisions, statistics
    /// and the synchronized flag.
    pub fn session(&self) -> &ReceiverSession {
        &self.session
    }
}
