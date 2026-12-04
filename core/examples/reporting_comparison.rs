//! Reporting policies compared on a deterministic fixture.
//!
//! The same quantized sinusoid drives all three policies: periodic
//! reporting spends a fixed transmission budget, send-on-delta spends it
//! on value changes, and the predictive policy spends it on prediction
//! errors while the receiver reconstructs skipped samples from a twin of
//! the same LMS predictor.
//!
//! Run with `make reporting`.

use std::f64::consts::TAU;

use entropymesh_core::{
    observations::{quantized_observations, Observation},
    reporting::{reconstruct, Reporter, ReportPolicy},
};

const LENGTH: usize = 192;
const PERIOD: f64 = 32.0;
const AMPLITUDE: f64 = 4.0;
const STEP: f64 = 0.5;

fn run(name: &str, policy: &ReportPolicy, observations: &[Observation]) {
    let mut reporter = Reporter::new(policy.clone()).unwrap();
    let mut transmitted = Vec::new();
    for observation in observations {
        if reporter.consider(observation).unwrap() {
            transmitted.push(*observation);
        }
    }
    let reconstruction = reconstruct(&transmitted, observations.len(), policy).unwrap();
    let mut squared = 0.0;
    let mut max_error = 0.0f64;
    for (actual, reconstructed) in observations.iter().zip(&reconstruction) {
        let error = (actual.sample - reconstructed.sample).abs();
        squared += error * error;
        if error > max_error {
            max_error = error;
        }
    }
    let rmse = (squared / observations.len() as f64).sqrt();
    let share = 100.0 * transmitted.len() as f64 / observations.len() as f64;
    println!("{name}: transmitted {}/{}, reconstruction RMSE {rmse:.4}, max error {max_error:.4}", transmitted.len(), observations.len());
    println!("    transmission share {share:.1}% of the full stream");
}

fn main() {
    let raw: Vec<f64> = (0..LENGTH)
        .map(|t| AMPLITUDE * (TAU * t as f64 / PERIOD).sin())
        .collect();
    let observations = quantized_observations(&raw, STEP).unwrap();

    println!(
        "fixture: quantized sine, {LENGTH} samples, period {PERIOD}, amplitude {AMPLITUDE}, step {STEP}"
    );
    run(
        "periodic      (period 4)",
        &ReportPolicy::Periodic { period: 4 },
        &observations,
    );
    run(
        "send-on-delta (tol 0.5) ",
        &ReportPolicy::SendOnDelta { tolerance: 0.5 },
        &observations,
    );
    run(
        "predictive    (tol 0.5) ",
        &ReportPolicy::Predictive {
            order: 2,
            learning_rate: 0.5,
            tolerance: 0.5,
        },
        &observations,
    );
    let policy = ReportPolicy::Predictive {
        order: 2,
        learning_rate: 0.5,
        tolerance: 0.5,
    };
    let mut reporter = Reporter::new(policy).unwrap();
    for observation in &observations {
        reporter.consider(observation).unwrap();
    }
    println!("    predictive twin final weights = {:?}", reporter.predictor().unwrap().weights());
    println!();
    println!("All three policies report over the identical causal stream. The predictive policy");
    println!("keeps every reconstruction error within its tolerance by construction: it");
    println!("transmits exactly when the prediction error strictly exceeds the tolerance, and");
    println!("the receiver replays the same LMS twin trajectory from the transmitted subset");
    println!("alone.");
    println!();
    println!("Weight updates happen only at transmission events, because the receiver must be");
    println!("able to replicate every update from transmitted data alone. The normalized LMS");
    println!("update makes each surviving update a near-full step, so the twin locks on");
    println!("early. On this fixture the predictive policy then spends fewer transmissions");
    println!("than send-on-delta at the same tolerance while every reconstruction error");
    println!("stays within its bound. Sweeping the tolerance against traffic and distortion");
    println!("is the communication-distortion experiment. This is a deterministic fixture.");
}
