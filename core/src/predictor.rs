//! Causal one-step prediction with normalized least-mean squares.
//!
//! The predictor keeps one weight per tap of a sliding history window. At
//! every step it first forms a prediction from the strictly past samples in
//! the window, then absorbs the new sample and adapts the weights in the
//! direction that reduces the squared prediction error. It never inspects
//! the sample it is about to predict, so live sensing and synchronized
//! replay produce identical prediction trajectories.
//!
//! The update rule is normalized least-mean squares,
//! `w <- w + mu * e * x / (c + x^T x)`: the gradient step of B. Widrow and
//! M. E. Hoff, "Adaptive Switching Circuits", IRE WESCON Convention Record 4,
//! 96–104 (1960), with the per-sample normalization introduced by
//! J. Nagumo and A. Noda, "A learning method for system identification",
//! IEEE Transactions on Automatic Control 12, 282–287 (1967).
//! Dividing by the window energy
//! makes the step independent of the input scale: with `mu` near one, one
//! update nearly cancels the current sample's error, and convergence no
//! longer depends on the eigenvalue spread of the input correlation
//! matrix.
//!
//! The per-sample error contraction factor is `1 - mu * rho` with
//! `rho = x^T x / (c + x^T x)` in `[0, 1)`, so every `mu` in `(0, 2)` is
//! contractive for every input and the constructor enforces that range.
//! The fixed floor [`REGULARIZATION`] is a numerical guard for near-empty
//! windows. Below a window energy of about `c` the update gracefully
//! degrades toward a plain gradient step.

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

use crate::{checked_length, CoreError};

/// Denominator floor of the normalized update. It guards the division on
/// near-zero windows and sets the window-energy scale below which the
/// update degrades toward a plain gradient step.
const REGULARIZATION: f64 = 1.0;

/// Adaptive causal one-step predictor trained by normalized least-mean
/// squares.
///
/// The history window starts filled with zeros, so the first prediction of a
/// fresh predictor is exactly zero. Missing history is treated as zeros
/// until the window has filled once.
#[derive(Debug, Clone)]
pub struct LmsPredictor {
    learning_rate: f64,
    weights: Vec<f64>,
    window: VecDeque<f64>,
}

impl LmsPredictor {
    /// Creates a predictor with `order` taps and the given learning rate.
    ///
    /// # Examples
    ///
    /// ```
    /// use entropymesh_core::predictor::LmsPredictor;
    ///
    /// let mut predictor = LmsPredictor::new(1, 0.5).unwrap();
    /// assert_eq!(predictor.predict(), 0.0);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidOrder`] if `order` is zero and
    /// [`CoreError::InvalidLearningRate`] if `learning_rate` is not finite
    /// or not strictly between 0 and 2.
    pub fn new(order: usize, learning_rate: f64) -> Result<Self, CoreError> {
        if order == 0 {
            return Err(CoreError::InvalidOrder { order });
        }
        if !learning_rate.is_finite() || learning_rate <= 0.0 || learning_rate >= 2.0 {
            return Err(CoreError::InvalidLearningRate {
                value: learning_rate,
            });
        }
        Ok(Self {
            learning_rate,
            weights: vec![0.0; order],
            window: VecDeque::from(vec![0.0; order]),
        })
    }

    /// Predicts the next sample from the current history window.
    ///
    /// The result is the dot product of the tap weights with the window,
    /// oldest sample first.
    pub fn predict(&self) -> f64 {
        self.weights
            .iter()
            .zip(&self.window)
            .map(|(weight, past)| weight * past)
            .sum()
    }

    /// Absorbs `sample` and returns the prediction error `sample - predict()`
    /// formed before the sample was seen.
    ///
    /// After the error is measured, each tap weight moves by
    /// `learning_rate * error * window_tap / (c + window_energy)`; the new
    /// sample then enters the window and the oldest sample leaves it.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::NonFiniteSample`] if `sample` is not finite. The
    /// predictor is left unchanged in that case.
    pub fn observe(&mut self, sample: f64) -> Result<f64, CoreError> {
        if !sample.is_finite() {
            return Err(CoreError::NonFiniteSample { value: sample });
        }
        let prediction = self.predict();
        let error = sample - prediction;
        let energy: f64 = self.window.iter().map(|past| past * past).sum();
        let step = self.learning_rate * error / (REGULARIZATION + energy);
        for (weight, &past) in self.weights.iter_mut().zip(&self.window) {
            *weight += step * past;
        }
        self.window.push_back(sample);
        self.window.pop_front();
        Ok(error)
    }

    /// Runs [`observe`](Self::observe) over `samples` and returns the
    /// per-step prediction errors in order.
    ///
    /// The errors of any prefix equal the errors of training on the prefix
    /// alone, which is the causality property the synchronized replay
    /// semantics rely on.
    ///
    /// The whole slice is validated before any state changes, so a rejected
    /// call leaves the predictor untouched.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::EmptyInput`] if `samples` is empty and
    /// [`CoreError::NonFiniteSample`] if any sample is not finite.
    pub fn train(&mut self, samples: &[f64]) -> Result<Vec<f64>, CoreError> {
        checked_length(samples.len())?;
        if let Some(&value) = samples.iter().find(|&&value| !value.is_finite()) {
            return Err(CoreError::NonFiniteSample { value });
        }
        let mut errors = Vec::with_capacity(samples.len());
        for &sample in samples {
            errors.push(self.observe(sample).expect("validated samples are finite"));
        }
        Ok(errors)
    }

    /// Current tap weights, oldest window position first.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
}
