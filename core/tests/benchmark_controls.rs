//! Exact controls for the benchmark loop and the reconstruction metrics.
//! The policy runs below are hand-traced on deterministic inputs. The
//! predictive control relies on the construction guarantee of the
//! synchronized replay: the reconstruction error stays within the tolerance
//! at every position.

use std::f64::consts::TAU;

use entropymesh_core::{
    benchmark::{reconstruction_metrics, run_policy},
    observations::{quantized_observations, Observation},
    reporting::{Reporter, ReportPolicy},
    CoreError,
};

const TOL: f64 = 1e-12;

fn approx(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= TOL,
        "expected {expected}, got {actual}"
    );
}

fn observation(index: u64, sample: f64) -> Observation {
    Observation { index, sample }
}

#[test]
fn periodic_run_matches_the_hand_trace() {
    // Samples 1..=9 with period 3 transmit at indices 0, 3, 6. The receiver
    // holds each transmitted sample for the following two positions.
    let observations: Vec<Observation> = (0..9u64)
        .map(|index| observation(index, f64::from(index as u8) + 1.0))
        .collect();
    let run = run_policy(&ReportPolicy::Periodic { period: 3 }, &observations).unwrap();
    let indices: Vec<u64> = run.transmitted.iter().map(|o| o.index).collect();
    assert_eq!(indices, [0, 3, 6]);
    let samples: Vec<f64> = run.reconstruction.iter().map(|o| o.sample).collect();
    assert_eq!(samples, [1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 7.0, 7.0, 7.0]);
}

#[test]
fn reconstruction_metrics_match_closed_forms() {
    // Errors |0-0| = 0, |1-0| = 1, |3-4| = 1.
    let metrics = reconstruction_metrics(&[0.0, 1.0, 3.0], &[0.0, 0.0, 4.0]).unwrap();
    approx(metrics.mean_absolute_error, 2.0 / 3.0);
    approx(metrics.root_mean_square_error, (2.0f64 / 3.0).sqrt());
    approx(metrics.max_absolute_error, 1.0);
}

#[test]
fn identical_slices_report_zero_error() {
    let metrics = reconstruction_metrics(&[1.5, -2.5], &[1.5, -2.5]).unwrap();
    approx(metrics.mean_absolute_error, 0.0);
    approx(metrics.root_mean_square_error, 0.0);
    approx(metrics.max_absolute_error, 0.0);
}

#[test]
fn metrics_reject_empty_mismatched_and_nonfinite_input() {
    assert_eq!(
        reconstruction_metrics(&[], &[]),
        Err(CoreError::EmptyInput)
    );
    assert_eq!(
        reconstruction_metrics(&[0.0], &[0.0, 1.0]),
        Err(CoreError::LengthMismatch { x_len: 1, y_len: 2 })
    );
    assert!(matches!(
        reconstruction_metrics(&[f64::NAN, 1.0], &[0.0, 1.0]),
        Err(CoreError::NonFiniteSample { .. })
    ));
    assert!(matches!(
        reconstruction_metrics(&[0.0, 1.0], &[0.0, f64::INFINITY]),
        Err(CoreError::NonFiniteSample { .. })
    ));
}

#[test]
fn empty_stream_is_rejected() {
    let policy = ReportPolicy::Periodic { period: 1 };
    assert_eq!(run_policy(&policy, &[]), Err(CoreError::EmptyInput));
}

#[test]
fn predictive_run_stays_within_tolerance_and_matches_the_manual_loop() {
    // Fixture of the reporting controls: order 4 twin, learning rate 2^-5,
    // tolerance 0.25. The policy transmits exactly when the prediction
    // error strictly exceeds the tolerance, so every reconstruction error
    // must sit within it.
    const LENGTH: usize = 64;
    const PERIOD: f64 = 16.0;
    const AMPLITUDE: f64 = 4.0;
    const STEP: f64 = 0.5;
    const ORDER: usize = 4;
    const LEARNING_RATE: f64 = 0.03125;
    const TOLERANCE: f64 = 0.25;

    let raw: Vec<f64> = (0..LENGTH)
        .map(|t| AMPLITUDE * (TAU * t as f64 / PERIOD).sin())
        .collect();
    let observations = quantized_observations(&raw, STEP).unwrap();
    let policy = ReportPolicy::Predictive {
        order: ORDER,
        learning_rate: LEARNING_RATE,
        tolerance: TOLERANCE,
    };
    let run = run_policy(&policy, &observations).unwrap();
    assert_eq!(run.transmitted[0].index, 0);
    assert!(
        run.transmitted.len() < LENGTH,
        "the twin should lock on and skip most samples"
    );

    // The transmitted subset must equal a manual reporter loop exactly.
    let mut reporter = Reporter::new(policy.clone()).unwrap();
    let mut manual = Vec::new();
    for observation in &observations {
        if reporter.consider(observation).unwrap() {
            manual.push(*observation);
        }
    }
    assert_eq!(run.transmitted, manual);

    for (position, observation) in observations.iter().enumerate() {
        let error = (observation.sample - run.reconstruction[position].sample).abs();
        assert!(
            error <= TOLERANCE,
            "index {position}: error {error} exceeds tolerance {TOLERANCE}"
        );
    }
}
