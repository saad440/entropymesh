//! Cooperative one-step prediction: local versus neighbour-augmented.
//!
//! The target process is `X_{t+1} = alpha * X_t + beta * Y_t + delta * N_t`,
//! where `Y_t` is a neighbour's fair ±1 level of the same round and `N_t`
//! is an independent fair ±1 innovation. Two causal normalized-LMS
//! predictors forecast the identical target stream at identical evaluation
//! times. The local predictor sees only the target's own history. The
//! augmented predictor additionally sees the neighbour's log: it keeps the
//! same number of target taps plus an equal number of neighbour taps and
//! adapts only on the target samples, so the unpredictable neighbour
//! series cannot drag the shared weights toward zero.
//!
//! Because the neighbour level is independent of the target's past, the
//! best local one-step predictor is `alpha * X_t` with residual variance
//! `beta^2 + delta^2`, while the augmented predictor can represent
//! `alpha * X_t + beta * Y_t` exactly and leaves residual variance
//! `delta^2`. The population residual variance ratio is therefore
//! `delta^2 / (beta^2 + delta^2)`, printed next to the measured one.
//!
//! The neighbour log is read ideally: complete, aligned and unquantized.
//! An actual radio exchange adds loss, quantization and delay, so the
//! measured gains upper-bound what received neighbour data could achieve.
//! An irrelevant neighbour drawn from an independent process serves as the
//! null control: its extra taps must learn nothing systematic.
//!
//! These are prediction metrics. Translating the residual variance ratio
//! into bits would require Gaussian assumptions that the ±1 drives do not
//! satisfy.
//!
//! Run with `make cooperative`.

use entropymesh_core::{
    predictor::{AugmentedPredictor, LmsPredictor},
    sequences::arx1_driver,
};

/// Aligned samples per series.
const LENGTH: usize = 400_000;
/// Seed of the coupled target process. The irrelevant control neighbour is
/// the source of an independent process with seed `SEED + 1`.
const SEED: u64 = 42;
/// Autoregressive coefficient of the target.
const ALPHA: f64 = 0.5;
/// Innovation scale.
const DELTA: f64 = 1.0;
/// Target taps of the local predictor. The augmented predictor keeps the
/// same number of target taps plus the same number of neighbour taps.
const TARGET_ORDER: usize = 2;
/// A small rate keeps the steady-state weight noise (misadjustment) well
/// below the residuals being compared; tracking speed is irrelevant on a
/// fixed synthetic process.
const LEARNING_RATE: f64 = 0.1;
/// Evaluation starts after this many samples so both predictors have
/// settled from their zero windows; the remaining times are matched.
const WARMUP: usize = 1_000;

/// Residual mean square over the matched evaluation window. The residuals
/// are zero-mean up to estimation error, so this is the residual variance.
fn residual_variance(errors: &[f64]) -> f64 {
    errors[WARMUP..]
        .iter()
        .map(|error| error * error)
        .sum::<f64>()
        / (errors.len() - WARMUP) as f64
}

/// Residuals of both predictors on one target stream, in matched order:
/// index `t` of either vector is the error predicting `X_t` from strictly
/// earlier samples.
fn matched_residuals(target: &[f64], neighbour: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut local = LmsPredictor::new(TARGET_ORDER, LEARNING_RATE).unwrap();
    let local_errors = local.train(target).unwrap();

    let mut augmented = AugmentedPredictor::new(TARGET_ORDER, LEARNING_RATE).unwrap();
    let augmented_errors = augmented.train(target, neighbour).unwrap();

    assert_eq!(local_errors.len(), augmented_errors.len());
    (local_errors, augmented_errors)
}

fn main() {
    println!("predictors: causal NLMS, learning rate {LEARNING_RATE}");
    println!("local: order {TARGET_ORDER} on the target stream");
    println!(
        "augmented: order {TARGET_ORDER} target taps + {TARGET_ORDER} neighbour taps, adapting only on target samples"
    );
    println!(
        "process: X_t+1 = {ALPHA} X_t + beta Y_t + {DELTA} N_t, Y and N independent fair ±1 levels"
    );
    println!(
        "samples: {LENGTH}, matched evaluation: samples {WARMUP}..{}, seed: {SEED}",
        LENGTH - 1
    );
    println!("neighbour access: ideal complete aligned log (radio reception would add loss and delay)");
    println!();
    println!(" beta   local var    aug var     ratio   population  RMSE gain");
    for &coupling in &[2.0, 1.0, 0.5] {
        let (source, target) = arx1_driver(LENGTH, ALPHA, coupling, DELTA, SEED);
        let (local_errors, augmented_errors) = matched_residuals(&target, &source);
        let local_variance = residual_variance(&local_errors);
        let augmented_variance = residual_variance(&augmented_errors);
        let ratio = augmented_variance / local_variance;
        let population = DELTA * DELTA / (coupling * coupling + DELTA * DELTA);
        let rmse_gain = 1.0 - ratio.sqrt();
        println!(
            " {coupling:>4.1}  {local_variance:>10.6}  {augmented_variance:>10.6}  {ratio:.6}   {population:.6}     {:>4.1}%",
            rmse_gain * 100.0
        );
    }
    println!();
    println!("The measured ratios approach the population ratio delta^2/(beta^2+delta^2):");
    println!("the augmented predictor's neighbour taps cancel the coupled term that the");
    println!("local predictor cannot see. Residual online adaptation adds a small");
    println!("steady-state excess error (misadjustment) that shrinks with the learning");
    println!("rate, so finite runs deviate slightly from the anchors.");

    // Mechanistic check at coupling 1.0: the final taps should approximate
    // [~0, alpha, ~0, beta] -- the newest target tap learns the
    // autoregressive coefficient, the newest neighbour tap learns the
    // coupling, and the stale taps vanish because the recursion is
    // first-order in both series.
    let (source_at_one, target_at_one) = arx1_driver(LENGTH, ALPHA, 1.0, DELTA, SEED);
    let mut augmented = AugmentedPredictor::new(TARGET_ORDER, LEARNING_RATE).unwrap();
    augmented
        .train(&target_at_one, &source_at_one)
        .unwrap();
    println!(
        "final augmented taps at coupling 1.0 (x_t-1, x_t, y_t-1, y_t): {:?}",
        augmented.weights()
    );

    // Null control: same target stream and evaluation times, but the
    // offered neighbour log comes from an independent process.
    let (irrelevant, _) = arx1_driver(LENGTH, ALPHA, 1.0, DELTA, SEED + 1);
    let (local_errors, augmented_errors) = matched_residuals(&target_at_one, &irrelevant);
    let ratio = residual_variance(&augmented_errors) / residual_variance(&local_errors);
    println!();
    println!(
        "irrelevant-source control at coupling 1.0 (neighbour seed {}): ratio {ratio:.6}",
        SEED + 1
    );
    println!();
    println!("With the irrelevant neighbour the ratio stays near one: the extra taps learn");
    println!("nothing systematic and the predictors differ only by estimation noise, with");
    println!("a few extra degrees of freedom able to help slightly on finite samples. The");
    println!("learned coupling above is the predictive counterpart of what the");
    println!("transfer-entropy experiment measures in bits for the discrete delayed driver.");
}
