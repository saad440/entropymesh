//! Causal one-step prediction against a zero-order-hold baseline.
//!
//! A quantized sinusoid with period 32 samples serves as the deterministic
//! fixture. Both predictors are causal: they predict strictly from past
//! samples. The zero-order hold repeats the last sample and ignores the
//! oscillation. The adaptive least-mean-squares predictor learns it online
//! from the same stream.
//!
//! Run with `make predictor`.

use std::f64::consts::TAU;

use entropymesh_core::{
    observations::quantized_observations,
    predictor::LmsPredictor,
};

const LENGTH: usize = 192;
const PERIOD: f64 = 32.0;
const AMPLITUDE: f64 = 4.0;
const STEP: f64 = 0.5;
const ORDER: usize = 4;
const LEARNING_RATE: f64 = 0.5;

fn mean_absolute_error(errors: &[f64]) -> f64 {
    errors.iter().map(|error| error.abs()).sum::<f64>() / errors.len() as f64
}

fn main() {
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

    let mut predictor = LmsPredictor::new(ORDER, LEARNING_RATE).unwrap();
    let lms_errors = predictor.train(&samples).unwrap();
    let lms_mae = mean_absolute_error(&lms_errors[1..]);

    println!(
        "fixture: quantized sine, {LENGTH} samples, period {PERIOD}, amplitude {AMPLITUDE}, step {STEP}"
    );
    println!("predictor: LMS order {ORDER}, learning rate {LEARNING_RATE}");
    println!("evaluation: samples 1..{LENGTH} (the first sample has no causal predecessor)");
    println!("zero-order hold mean absolute error = {hold_mae:.6}");
    println!("LMS            mean absolute error = {lms_mae:.6}");
    println!("error reduction = {:.1}%", (1.0 - lms_mae / hold_mae) * 100.0);
    println!("final LMS tap weights = {:?}", predictor.weights());
    println!();
    println!("Both predictors are causal: each prediction uses strictly past samples, so");
    println!("a receiver running the same predictor reconstructs the same trajectory");
    println!("without receiving every sample. The temporal structure the LMS predictor");
    println!("exploits here is what the active information storage experiment");
    println!("quantifies in bits. This is a deterministic fixture, not a statistical");
    println!("benchmark of a sensor process.");
}
