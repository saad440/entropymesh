//! Exact controls for the causal predictor and the quantization. Every
//! asserted value is a dyadic rational computed by hand from the update
//! rule, so all comparisons are exact.
//!
//! The alternating control is the same fixture that the active information
//! storage experiment measures as one bit of storage per symbol at history
//! length one. Here the least-mean-squares predictor converts that stored
//! information into vanishing prediction error online.

use std::f64::consts::TAU;

use entropymesh_core::{
    observations::{quantize, quantized_observations},
    predictor::LmsPredictor,
    sequences::alternating,
    CoreError,
};

#[test]
fn fresh_predictor_predicts_zero() {
    let predictor = LmsPredictor::new(3, 0.5).unwrap();
    assert_eq!(predictor.predict(), 0.0);
}

#[test]
fn constant_sequence_errors_halve_once_weights_engage() {
    // Order one, mu = 1, constant input: the window of ones carries energy
    // one, so the normalized denominator is always two and the effective
    // plain-LMS rate is 1/2. The error halves every step after the zero
    // window stops blocking the update.
    let mut predictor = LmsPredictor::new(1, 1.0).unwrap();
    let errors = predictor.train(&[1.0; 8]).unwrap();
    let expected = [1.0, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625];
    assert_eq!(errors, expected);
    assert_eq!(predictor.predict(), 0.9921875); // 1 - 2^-7
    assert_eq!(predictor.weights(), &[0.9921875]);
}

#[test]
fn alternating_sequence_converges_to_exact_weights() {
    // A two-tap linear model of the alternating control is x_t = x_t-2, so
    // the weights converge towards [1, 0] with w1 pinned at exactly zero
    // (its window tap is zero whenever the error is nonzero).
    let sequence: Vec<f64> = alternating(16).iter().map(|&s| f64::from(s)).collect();
    let mut predictor = LmsPredictor::new(2, 1.0).unwrap();
    let errors = predictor.train(&sequence).unwrap();
    let expected = [
        0.0, 1.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.25, 0.0, 0.125, 0.0, 0.0625, 0.0, 0.03125, 0.0,
        0.015625,
    ];
    assert_eq!(errors, expected);
    assert_eq!(predictor.weights(), &[0.9921875, 0.0]); // [1 - 2^-7, 0]
    assert_eq!(predictor.predict(), 0.0); // correctly predicts the next 0
}

#[test]
fn training_errors_satisfy_the_causal_prefix_property() {
    // No future leakage: training on A followed by B must reproduce the
    // errors of training on A alone, and the predictor state at the
    // prefix boundary must be identical. After the boundary the long run
    // continues to adapt, so only the boundary state can match.
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [7.0, 8.0];
    let mut short = LmsPredictor::new(3, 0.25).unwrap();
    let mut long = LmsPredictor::new(3, 0.25).unwrap();
    let short_errors = short.train(&a).unwrap();

    let mut prefix_errors = Vec::with_capacity(a.len());
    for &sample in &a {
        prefix_errors.push(long.observe(sample).unwrap());
    }
    assert_eq!(prefix_errors, short_errors);
    assert_eq!(long.weights(), short.weights());

    let tail_errors = long.train(&b).unwrap();
    assert_eq!(tail_errors.len(), b.len());
}

#[test]
fn quantization_snaps_to_the_lattice() {
    assert_eq!(quantize(0.37, 0.25).unwrap(), 0.25);
    assert_eq!(quantize(0.625, 0.25).unwrap(), 0.75); // halfway away from zero
    assert_eq!(quantize(-0.3, 0.25).unwrap(), -0.25);
    assert_eq!(quantize(4.9, 1.0).unwrap(), 5.0);
}

#[test]
fn quantized_observations_carry_sequential_indices() {
    let observations = quantized_observations(&[0.3, 0.6, 0.9], 0.25).unwrap();
    let indices: Vec<u64> = observations.iter().map(|o| o.index).collect();
    let samples: Vec<f64> = observations.iter().map(|o| o.sample).collect();
    assert_eq!(indices, [0, 1, 2]);
    assert_eq!(samples, [0.25, 0.5, 1.0]);
}

#[test]
fn invalid_configuration_is_rejected() {
    assert!(matches!(
        LmsPredictor::new(0, 0.5),
        Err(CoreError::InvalidOrder { order: 0 })
    ));
    assert!(matches!(
        LmsPredictor::new(1, 0.0),
        Err(CoreError::InvalidLearningRate { value: 0.0 })
    ));
    assert!(matches!(
        LmsPredictor::new(1, -1.0),
        Err(CoreError::InvalidLearningRate { value: -1.0 })
    ));
    assert!(matches!(
        LmsPredictor::new(1, 2.0),
        Err(CoreError::InvalidLearningRate { value: 2.0 })
    ));
    assert_eq!(
        quantize(1.0, 0.0),
        Err(CoreError::InvalidParameter {
            name: "quantization step",
            value: 0.0
        })
    );
}

#[test]
fn invalid_inputs_are_rejected_without_state_change() {
    let mut predictor = LmsPredictor::new(2, 0.5).unwrap();
    assert_eq!(predictor.train(&[]), Err(CoreError::EmptyInput));
    let error = predictor.train(&[1.0, f64::NAN]).unwrap_err();
    assert!(matches!(error, CoreError::NonFiniteSample { .. }));
    // Validation happens before any state change.
    assert_eq!(predictor.weights(), &[0.0, 0.0]);
    assert_eq!(predictor.predict(), 0.0);
    assert!(matches!(
        quantize(f64::NAN, 1.0),
        Err(CoreError::NonFiniteSample { .. })
    ));
}

#[test]
fn lms_beats_zero_order_hold_on_a_smooth_signal() {
    // A quantized sinusoid is deterministic; both predictors are evaluated
    // causally on identical streams. The adaptive predictor must clearly win
    // once it has locked onto the oscillation.
    const LENGTH: usize = 192;
    const PERIOD: f64 = 32.0;
    const AMPLITUDE: f64 = 4.0;
    const STEP: f64 = 0.5;
    let raw: Vec<f64> = (0..LENGTH)
        .map(|t| AMPLITUDE * (TAU * t as f64 / PERIOD).sin())
        .collect();
    let observations = quantized_observations(&raw, STEP).unwrap();
    let samples: Vec<f64> = observations.iter().map(|o| o.sample).collect();

    let hold_errors: Vec<f64> = samples
        .windows(2)
        .map(|pair| (pair[1] - pair[0]).abs())
        .collect();
    let hold_mae = mean_absolute_error(&hold_errors);

    let mut predictor = LmsPredictor::new(4, 0.5).unwrap();
    let lms_errors = predictor.train(&samples).unwrap();
    let lms_mae = mean_absolute_error(&lms_errors[1..]);

    assert!(
        lms_mae < hold_mae,
        "LMS MAE {lms_mae} should beat hold MAE {hold_mae}"
    );
    assert!(
        lms_mae < 0.75 * hold_mae,
        "LMS MAE {lms_mae} should be well below hold MAE {hold_mae}"
    );
}

fn mean_absolute_error(errors: &[f64]) -> f64 {
    errors.iter().map(|error| error.abs()).sum::<f64>() / errors.len() as f64
}
