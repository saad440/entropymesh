//! Controls for the cooperative prediction comparison. The fixture's
//! population anchors are exact: with unit-variance ±1 drives, local
//! one-step prediction from the target's own history leaves residual
//! variance `beta^2 + delta^2`, neighbour-augmented prediction leaves
//! `delta^2`, and an irrelevant neighbour leaves the ratio at one.

use entropymesh_core::{
    predictor::{AugmentedPredictor, LmsPredictor},
    sequences::arx1_driver,
    CoreError,
};

/// Scale of the statistical controls below: large enough that the
/// normalized-LMS residuals have settled, small enough to stay quick.
const LENGTH: usize = 30_000;
const WARMUP: usize = 1_000;
const ALPHA: f64 = 0.5;
const BETA: f64 = 1.0;
const DELTA: f64 = 1.0;
const SEED: u64 = 42;
const TARGET_ORDER: usize = 2;
const LEARNING_RATE: f64 = 0.1;

#[test]
fn fresh_augmented_predictor_predicts_zero() {
    let predictor = AugmentedPredictor::new(3, 0.5).unwrap();
    assert_eq!(predictor.predict(), 0.0);
}

#[test]
fn constant_pair_errors_shrink_by_a_third_each_step() {
    // Order one, mu = 1, both series constant at one: the concatenated
    // window carries energy 2, the normalized denominator is always 3
    // and the error shrinks by a factor of three per step once the
    // zero windows stop blocking the update. The comparison uses a
    // tolerance because thirds are not dyadic.
    let mut predictor = AugmentedPredictor::new(1, 1.0).unwrap();
    let errors = predictor.train(&[1.0; 5], &[1.0; 5]).unwrap();
    let expected = [1.0, 1.0, 1.0 / 3.0, 1.0 / 9.0, 1.0 / 27.0];
    for (error, expected) in errors.iter().zip(expected) {
        assert!((error - expected).abs() < 1e-12, "{error} vs {expected}");
    }
    // After the last update the weights are one third-step further on.
    assert!((predictor.predict() - 80.0 / 81.0).abs() < 1e-12);
    let weights = predictor.weights();
    assert!((weights[0] - 40.0 / 81.0).abs() < 1e-12, "target tap {weights:?}");
    assert!((weights[1] - 40.0 / 81.0).abs() < 1e-12, "neighbour tap {weights:?}");
}

#[test]
fn training_errors_satisfy_the_causal_prefix_property() {
    // No future leakage: training on A followed by B must reproduce the
    // errors of training on A alone, and the predictor state at the
    // prefix boundary must be identical.
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [7.0, 8.0];
    let mut short = AugmentedPredictor::new(2, 0.25).unwrap();
    let mut long = AugmentedPredictor::new(2, 0.25).unwrap();
    let short_errors = short.train(&a, &a).unwrap();

    let mut prefix_errors = Vec::with_capacity(a.len());
    for (index, &sample) in a.iter().enumerate() {
        prefix_errors.push(long.observe(sample, a[index]).unwrap());
    }
    assert_eq!(prefix_errors, short_errors);
    assert_eq!(long.weights(), short.weights());

    let tail_errors = long.train(&b, &b).unwrap();
    assert_eq!(tail_errors.len(), b.len());
}

#[test]
fn invalid_configuration_is_rejected() {
    assert!(matches!(
        AugmentedPredictor::new(0, 0.5),
        Err(CoreError::InvalidOrder { order: 0 })
    ));
    assert!(matches!(
        AugmentedPredictor::new(1, 0.0),
        Err(CoreError::InvalidLearningRate { value: 0.0 })
    ));
    assert!(matches!(
        AugmentedPredictor::new(1, 2.0),
        Err(CoreError::InvalidLearningRate { value: 2.0 })
    ));
}

#[test]
fn invalid_inputs_are_rejected_without_state_change() {
    let mut predictor = AugmentedPredictor::new(2, 0.5).unwrap();
    assert_eq!(
        predictor.train(&[1.0], &[1.0, 2.0]),
        Err(CoreError::LengthMismatch {
            x_len: 1,
            y_len: 2
        })
    );
    assert_eq!(predictor.train(&[], &[]), Err(CoreError::EmptyInput));
    assert!(matches!(
        predictor.train(&[f64::NAN], &[1.0]),
        Err(CoreError::NonFiniteSample { .. })
    ));
    assert!(matches!(
        predictor.train(&[1.0], &[f64::NAN]),
        Err(CoreError::NonFiniteSample { .. })
    ));
    // Validation happens before any state change.
    assert_eq!(predictor.weights(), &[0.0; 4]);
    assert_eq!(predictor.predict(), 0.0);
}

/// Residual mean square over the matched evaluation window.
fn residual_variance(errors: &[f64]) -> f64 {
    errors[WARMUP..]
        .iter()
        .map(|error| error * error)
        .sum::<f64>()
        / (errors.len() - WARMUP) as f64
}

/// Residuals of both predictors on the seeded target stream, in matched
/// order: index `t` of either vector is the error predicting `X_t`.
fn matched_residuals(neighbour: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (_, target) = arx1_driver(LENGTH, ALPHA, BETA, DELTA, SEED);
    let mut local = LmsPredictor::new(TARGET_ORDER, LEARNING_RATE).unwrap();
    let local_errors = local.train(&target).unwrap();
    let mut augmented = AugmentedPredictor::new(TARGET_ORDER, LEARNING_RATE).unwrap();
    let augmented_errors = augmented.train(&target, neighbour).unwrap();
    assert_eq!(local_errors.len(), augmented_errors.len());
    (local_errors, augmented_errors)
}

#[test]
fn augmented_predictor_tracks_the_population_ratio() {
    let (source, _) = arx1_driver(LENGTH, ALPHA, BETA, DELTA, SEED);
    let (local_errors, augmented_errors) = matched_residuals(&source);
    let ratio = residual_variance(&augmented_errors) / residual_variance(&local_errors);
    let population = DELTA * DELTA / (BETA * BETA + DELTA * DELTA);
    assert!(
        ratio < 0.75,
        "neighbour augmentation should reduce the residual clearly, got ratio {ratio}"
    );
    assert!(
        (ratio - population).abs() < 0.1,
        "ratio {ratio} should track the population anchor {population}"
    );
}

#[test]
fn irrelevant_neighbour_gives_no_systematic_gain() {
    let (irrelevant, _) = arx1_driver(LENGTH, ALPHA, BETA, DELTA, SEED + 1);
    let (local_errors, augmented_errors) = matched_residuals(&irrelevant);
    let ratio = residual_variance(&augmented_errors) / residual_variance(&local_errors);
    assert!(
        (ratio - 1.0).abs() < 0.1,
        "an irrelevant neighbour should not change the residual systematically, got ratio {ratio}"
    );
}

#[test]
fn augmented_weights_approach_the_coupling() {
    // Tap layout, oldest window position first:
    // [x_{t-1}, x_t, y_{t-1}, y_t]. The recursion is exactly
    // x_{t+1} = alpha x_t + beta y_t + delta n_t, so the newest taps
    // recover [alpha] and [beta] and the stale taps stay near zero, up to
    // adaptation noise.
    let (source, target) = arx1_driver(LENGTH, ALPHA, BETA, DELTA, SEED);
    let mut augmented = AugmentedPredictor::new(TARGET_ORDER, LEARNING_RATE).unwrap();
    augmented.train(&target, &source).unwrap();
    let weights = augmented.weights();
    assert!(
        weights[0].abs() < 0.15,
        "stale target tap {} should stay near zero",
        weights[0]
    );
    assert!(
        (weights[1] - ALPHA).abs() < 0.15,
        "newest target tap {} should approach alpha {ALPHA}",
        weights[1]
    );
    assert!(
        weights[2].abs() < 0.15,
        "stale neighbour tap {} should stay near zero",
        weights[2]
    );
    assert!(
        (weights[3] - BETA).abs() < 0.15,
        "newest neighbour tap {} should approach beta {BETA}",
        weights[3]
    );
}
