//! Causal one-step prediction with the least-mean-squares algorithm.
//!
//! The predictor keeps one weight per tap of a sliding history window. At
//! every step it first forms a prediction from the strictly past samples in
//! the window, then absorbs the new sample and adapts the weights in the
//! direction that reduces the squared prediction error. It never inspects
//! the sample it is about to predict, so live sensing and synchronized
//! replay produce identical prediction trajectories.
//!
//! The update rule is the classical least-mean-squares gradient step
//! `w <- w + mu * e * x`, after Widrow and Hoff, *Adaptive Switching
//! Circuits*, IRE WESCON Convention Record, part 4, 96–104 (1960).
//!
//! Plain LMS converges only for learning rates below a bound set by the
//! input power, roughly `0 < mu < 2 / (order * P)` with `P` the mean square
//! of the window contents. The constructor accepts any positive finite rate
//! and leaves the stability judgment to the caller, because `P` depends on
//! the signal.

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

use crate::{checked_length, CoreError};

/// Adaptive causal one-step predictor trained by least-mean squares.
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
    /// [`CoreError::InvalidParameter`] if `learning_rate` is zero, negative
    /// or not finite.
    pub fn new(order: usize, learning_rate: f64) -> Result<Self, CoreError> {
        if order == 0 {
            return Err(CoreError::InvalidOrder { order });
        }
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(CoreError::InvalidParameter {
                name: "learning rate",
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
    /// `learning_rate * error * window_tap`; the new sample then enters the
    /// window and the oldest sample leaves it.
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
        for (weight, &past) in self.weights.iter_mut().zip(&self.window) {
            *weight += self.learning_rate * error * past;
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
