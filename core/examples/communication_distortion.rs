//! Operational communication-distortion experiment.
//!
//! One matched causal trace drives every configuration. The trace is a
//! sinusoid quantized on two lattices: the coarse 0.5 step of the earlier
//! reporting experiments and a finer 0.125 step. On each lattice the
//! tolerance of the predictive policy and of send-on-delta is swept over
//! the same ladder, and periodic reporting runs at fixed budgets as a
//! reference.
//!
//! All traffic figures are simulated. A transmission is a reporting
//! decision on the host, and no radio transport is involved. Distortion is
//! measured against the quantized source trace, so the quantization floor
//! is part of every error figure.
//!
//! Run with `make distortion`.

use std::f64::consts::TAU;

use entropymesh_core::{
    benchmark::{reconstruction_metrics, run_policy, PolicyRun},
    conditional_entropy, entropy, mutual_information,
    observations::{quantize, quantized_observations, Observation},
    reporting::ReportPolicy,
    sequences::history_pairs,
};

const LENGTH: usize = 768;
const PERIOD: f64 = 32.0;
const AMPLITUDE: f64 = 4.0;
const ORDER: usize = 4;
const LEARNING_RATE: f64 = 0.03125; // 2^-5, stable on this fixture
const TOLERANCES: [f64; 5] = [0.125, 0.25, 0.5, 1.0, 2.0];
const PERIODIC_PERIODS: [usize; 4] = [2, 4, 8, 16];

struct LatticeSweep {
    observations: Vec<Observation>,
    source: Vec<i64>,
}

fn source_observations(step: f64) -> Vec<Observation> {
    let raw: Vec<f64> = (0..LENGTH)
        .map(|t| AMPLITUDE * (TAU * t as f64 / PERIOD).sin())
        .collect();
    quantized_observations(&raw, step).unwrap()
}

fn predictive_policy(tolerance: f64) -> ReportPolicy {
    ReportPolicy::Predictive {
        order: ORDER,
        learning_rate: LEARNING_RATE,
        tolerance,
    }
}

/// Maps lattice-aligned samples to integer lattice indices for the discrete
/// estimators. Rounding absorbs the floating-point representation error of
/// exact step multiples.
fn lattice_symbols(samples: &[f64], step: f64) -> Vec<i64> {
    samples
        .iter()
        .map(|&sample| (sample / step).round() as i64)
        .collect()
}

/// Re-quantizes a reconstruction on the source lattice. Predictive
/// reconstructions hold real-valued predictions, and the discrete
/// estimators need symbols on the source lattice.
fn replay_symbols(reconstruction: &[Observation], step: f64) -> Vec<i64> {
    let quantized: Vec<f64> = reconstruction
        .iter()
        .map(|observation| quantize(observation.sample, step).unwrap())
        .collect();
    lattice_symbols(&quantized, step)
}

fn report_run(
    label: &str,
    policy: &ReportPolicy,
    observations: &[Observation],
    source: &[i64],
    step: f64,
) {
    let run = run_policy(policy, observations).unwrap();
    let actual: Vec<f64> = observations.iter().map(|o| o.sample).collect();
    let reconstructed: Vec<f64> = run.reconstruction.iter().map(|o| o.sample).collect();
    let metrics = reconstruction_metrics(&actual, &reconstructed).unwrap();
    let coupling = mutual_information(source, &replay_symbols(&run.reconstruction, step)).unwrap();
    let share = 100.0 * run.transmitted.len() as f64 / observations.len() as f64;
    let policy_name = match policy {
        ReportPolicy::Periodic { period } => format!("period {period}"),
        ReportPolicy::SendOnDelta { .. } => "send-on-delta".to_string(),
        ReportPolicy::Predictive { .. } => "predictive".to_string(),
    };
    let rmse = metrics.root_mean_square_error;
    let mae = metrics.mean_absolute_error;
    let max = metrics.max_absolute_error;
    println!("  {label:>9}  {policy_name:<13}  {share:5.1}%  {rmse:5.3}  {mae:5.3}  {max:5.3}  {coupling:6.3}");
}

fn sweep(step: f64) -> LatticeSweep {
    let observations = source_observations(step);
    let samples: Vec<f64> = observations.iter().map(|o| o.sample).collect();
    let source = lattice_symbols(&samples, step);
    let mut occupied = source.clone();
    occupied.sort_unstable();
    occupied.dedup();
    println!();
    println!(
        "lattice step {step}: {} occupied levels, {LENGTH} samples",
        occupied.len()
    );
    println!("  {:>9}  {:<13}  {:>5}  {:>5}  {:>5}  {:>5}  {:>6}", "tolerance", "policy", "share", "RMSE", "MAE", "max", "I(s;r)");
    for &tolerance in &TOLERANCES {
        let label = format!("{tolerance:.3}");
        report_run(
            &label,
            &predictive_policy(tolerance),
            &observations,
            &source,
            step,
        );
        report_run(
            &label,
            &ReportPolicy::SendOnDelta { tolerance },
            &observations,
            &source,
            step,
        );
    }
    for &period in &PERIODIC_PERIODS {
        report_run(
            "fixed",
            &ReportPolicy::Periodic { period },
            &observations,
            &source,
            step,
        );
    }
    LatticeSweep {
        observations,
        source,
    }
}

fn information_line(name: &str, symbols: &[i64]) {
    let (histories, nexts) = history_pairs(symbols, 1);
    let marginal = entropy(&nexts).unwrap();
    let residual = conditional_entropy(&nexts, &histories).unwrap();
    let stored = mutual_information(&nexts, &histories).unwrap();
    println!("  {name:<26} H = {marginal:.3}   H(next|prev) = {residual:.3}   I(next;prev) = {stored:.3}");
}

fn predictive_run(observations: &[Observation], tolerance: f64) -> PolicyRun {
    run_policy(&predictive_policy(tolerance), observations).unwrap()
}

fn main() {
    println!("fixture: sinusoid, {LENGTH} samples, period {PERIOD}, amplitude {AMPLITUDE}");
    println!("predictive twin: LMS order {ORDER}, learning rate {LEARNING_RATE}");
    println!("all traffic figures below are simulated: a transmission is a reporting");
    println!("decision on the host, and no radio transport is involved.");

    let coarse = sweep(0.5);
    let fine = sweep(0.125);

    println!();
    println!("how to read the tables:");
    println!("- share: simulated transmission share of the matched trace.");
    println!("- RMSE, MAE, max: reconstruction error against the quantized source");
    println!("  trace, learning transient included.");
    println!("- I(s;r): plug-in mutual information between source and replay lattice");
    println!("  indices, in bits. Higher means more source structure survives the");
    println!("  communication.");
    println!("- To compare policies at equal cost, take a predictive row and the");
    println!("  periodic row with the nearest share, then compare the distortion");
    println!("  columns.");
    println!("- Tolerances near the lattice step leave no room to skip. Expect");
    println!("  shares near 100% there, and savings only for tolerances clearly above");
    println!("  the step.");

    println!();
    println!("temporal structure on lattice indices: plug-in estimates in bits per");
    println!(
        "symbol, {} aligned adjacent pairs, history length one, no wraparound.",
        LENGTH - 1
    );
    println!("Replay traces are re-quantized on the source lattice before counting.");
    println!("Compare each replay row with the source row at the same step. A drop");
    println!("in I(next;prev) shows that the policy removed temporal structure from");
    println!("the received trace.");
    println!();
    information_line("source, step 0.5", &coarse.source);
    let coarse_replay = predictive_run(&coarse.observations, 0.5);
    information_line(
        "replay tol 0.5, step 0.5",
        &replay_symbols(&coarse_replay.reconstruction, 0.5),
    );
    information_line("source, step 0.125", &fine.source);
    let fine_replay = predictive_run(&fine.observations, 0.5);
    information_line(
        "replay tol 0.5, step 0.125",
        &replay_symbols(&fine_replay.reconstruction, 0.125),
    );

    println!();
    println!("All information figures are finite-sample plug-in estimates on few");
    println!("levels and finite samples, so they are biased low. Use them to compare");
    println!("the traces in this run, not as claims about a sensor process. The");
    println!("experiment is deterministic: identical inputs reproduce every figure");
    println!("bit for bit.");
}
