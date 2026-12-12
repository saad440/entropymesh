//! Live stream processing for the serial observation trace.
//!
//! The firmware rounds each temperature reading to a fixed quantization
//! grid and feeds the quantized stream through the same causal machinery the
//! host experiments use: three [`Reporter`] policies observe every
//! quantized sample, and each trace row carries the predictive twin's
//! next-step prediction, the prediction error formed before the sample was
//! absorbed, and every policy's transmit decision and cumulative
//! transmission count.
//!
//! The printed prediction belongs to the predictive reporter's embedded
//! twin. That twin advances with the actual sample only on a transmission
//! and with its own prediction on every skip, which is exactly the
//! trajectory a receiver can replicate from the transmitted subset alone
//! (see the `reporting` module of `entropymesh-core`). A separate
//! predictor fed with every sample would follow a non-replicable
//! trajectory, so none is kept.
//!
//! A failed sensor reading contributes no observation: the stream index
//! does not advance and every reporter is left untouched, so captured
//! traces replay over a contiguous quantized stream.

use libm::round;

use entropymesh_core::{
    observations::{quantize, Observation},
    reporting::{Reporter, ReportPolicy},
    CoreError,
};

/// Quantization step for temperature, in degrees Celsius.
pub const QUANT_STEP_DEGC: f64 = 0.05;

/// Periodic policy schedule step in samples.
pub const PERIODIC_PERIOD: usize = 10;

/// Send-on-delta transmission threshold in degrees Celsius.
pub const DELTA_TOLERANCE_DEGC: f64 = 0.1;

/// Predictive twin order in taps.
pub const PREDICT_ORDER: usize = 4;

/// Predictive twin normalized LMS learning rate.
pub const PREDICT_LEARNING_RATE: f64 = 0.5;

/// Predictive transmission threshold on the prediction error, in degrees
/// Celsius.
pub const PREDICT_TOLERANCE_DEGC: f64 = 0.1;

/// Per-round diagnostics of the quantized stream.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Diagnostics {
    /// Stream position of this observation, starting at zero. Failed
    /// readings do not advance it. On the radio sender this doubles as the
    /// frame sequence number.
    pub index: u64,
    /// Quantized sample absorbed this round.
    pub quantized: f64,
    /// Quantization level index of the sample: the value carried on the
    /// wire, with `quantized == level * step`.
    pub level: i32,
    /// Prediction formed by the predictive twin before the sample was seen.
    pub prediction: f64,
    /// Strictly causal prediction error `quantized - prediction`, the
    /// quantity the predictive transmit decision is based on.
    pub error: f64,
    /// Periodic policy transmit decision for this round.
    pub tx_periodic: bool,
    /// Send-on-delta policy transmit decision for this round.
    pub tx_delta: bool,
    /// Predictive policy transmit decision for this round.
    pub tx_predictive: bool,
    /// Cumulative periodic transmissions so far.
    pub n_periodic: u64,
    /// Cumulative send-on-delta transmissions so far.
    pub n_delta: u64,
    /// Cumulative predictive transmissions so far.
    pub n_predictive: u64,
}

/// Sender-side stream processing for the live observation trace.
///
/// Holds the quantization state (the explicit stream index) and one
/// [`Reporter`] per policy. All policies observe the identical quantized
/// stream, so their counters are directly comparable on one capture.
pub struct Telemetry {
    index: u64,
    periodic: Reporter,
    delta: Reporter,
    predictive: Reporter,
}

impl Telemetry {
    /// Creates the stream processing state from the module constants.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError`] if any constant violates the reporter
    /// validation rules; the constants above are chosen to satisfy them.
    pub fn new() -> Result<Self, CoreError> {
        Ok(Self {
            index: 0,
            periodic: Reporter::new(ReportPolicy::Periodic {
                period: PERIODIC_PERIOD,
            })?,
            delta: Reporter::new(ReportPolicy::SendOnDelta {
                tolerance: DELTA_TOLERANCE_DEGC,
            })?,
            predictive: Reporter::new(ReportPolicy::Predictive {
                order: PREDICT_ORDER,
                learning_rate: PREDICT_LEARNING_RATE,
                tolerance: PREDICT_TOLERANCE_DEGC,
            })?,
        })
    }

    /// Quantizes `temperature_c` and advances all three reporting policies
    /// by one stream position.
    ///
    /// The prediction is read from the predictive twin before it absorbs
    /// the sample, so [`Diagnostics::error`] is the strictly causal error
    /// the transmit decision is based on.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::NonFiniteSample`] if `temperature_c` is not
    /// finite. The reporters cannot fail on a quantized (finite) sample,
    /// so an error leaves the whole stream processing state untouched.
    pub fn observe(&mut self, temperature_c: f64) -> Result<Diagnostics, CoreError> {
        self.process(temperature_c, false)
    }

    /// Like [`Telemetry::observe`], with the predictive policy's round
    /// forced to transmit for a heartbeat keyframe.
    ///
    /// A keyframe carries the actual sample on the wire even when the
    /// predictive policy would suppress the round, so the embedded twin
    /// must absorb the actual sample on exactly those rounds - that is
    /// what keeps it on the receiver twin's trajectory (see
    /// `consider_transmit`). The diagnostics still report the policy's own
    /// decision in [`Diagnostics::tx_predictive`]: a heartbeat is a radio
    /// emission, not a policy decision. The predictive transmission count
    /// advances as for a transmission, because the keyframe is on the
    /// wire.
    ///
    /// # Errors
    ///
    /// Same as [`Telemetry::observe`].
    pub fn observe_radio(
        &mut self,
        temperature_c: f64,
        heartbeat_due: bool,
    ) -> Result<Diagnostics, CoreError> {
        self.process(temperature_c, heartbeat_due)
    }

    /// Shared path of [`Telemetry::observe`] and
    /// [`Telemetry::observe_radio`].
    fn process(
        &mut self,
        temperature_c: f64,
        heartbeat_due: bool,
    ) -> Result<Diagnostics, CoreError> {
        let sample = quantize(temperature_c, QUANT_STEP_DEGC)?;
        // The same rounding `quantize` performs; the level index is the
        // wire value of the sample.
        let level = round(temperature_c / QUANT_STEP_DEGC) as i32;
        let observation = Observation {
            index: self.index,
            sample,
        };
        // Twin trajectory: predict before consider advances the twin.
        let prediction = self
            .predictive
            .predictor()
            .expect("predictive policy embeds a predictor")
            .predict();
        let error = sample - prediction;
        // quantize validated the sample, so consider cannot fail.
        let tx_periodic = self
            .periodic
            .consider(&observation)
            .expect("quantize validates the sample");
        let tx_delta = self
            .delta
            .consider(&observation)
            .expect("quantize validates the sample");
        let tx_predictive = if heartbeat_due {
            self.predictive
                .consider_transmit(&observation)
                .expect("quantize validates the sample")
        } else {
            self.predictive
                .consider(&observation)
                .expect("quantize validates the sample")
        };
        let diagnostics = Diagnostics {
            index: self.index,
            quantized: sample,
            level,
            prediction,
            error,
            tx_periodic,
            tx_delta,
            tx_predictive,
            n_periodic: self.periodic.transmitted(),
            n_delta: self.delta.transmitted(),
            n_predictive: self.predictive.transmitted(),
        };
        self.index += 1;
        Ok(diagnostics)
    }
}
