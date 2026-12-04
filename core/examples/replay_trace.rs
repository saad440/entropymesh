//! Replays a captured serial trace through the host-side pipeline.
//!
//! The firmware rounds every temperature reading to a fixed quantization
//! grid and advances three reporting policies live (`src/telemetry.rs` in the
//! firmware crate). Each trace row carries the predictive twin's
//! prediction, the prediction error, and every policy's transmit decision
//! and cumulative transmission count. This example recomputes the whole
//! stream on the host from the raw temperature column alone, using only
//! `entropymesh-core`, and compares the recomputed values against the
//! device-printed columns. Both sides run the same IEEE-754 arithmetic on
//! the same code path, so exact agreement is the expected outcome. The
//! comparison is made on the printed decimal text, because a value parsed
//! back from its print generally has different bits than the value that
//! was printed.
//!
//! On the quantized stream the example then reports the marginal entropy,
//! the one-step conditional entropy (active information storage at history
//! one) and the corresponding mutual information, and reconstructs the
//! predictive transmitted subset the way a receiver would.
//!
//! Usage: `make capture` records the serial stream into the default trace
//! file `output/trace.csv`, then `make replay` replays it. Both accept
//! an explicit `TRACE=<path>`. The example itself takes a file path
//! argument, or reads stdin when run without one. `make capture` discards
//! bytes up to the first newline, because the resumed stream after the
//! reader attaches starts mid-line with a garbled merge. Rows before the
//! last data header are discarded, so resetting the board during a capture
//! yields a boot-aligned replay. Short traces illustrate the workflow. They
//! are not reliable population estimates.

use std::io::{self, Read};
use std::process::exit;

use entropymesh_core::{
    conditional_entropy, entropy, mutual_information,
    observations::{quantize, Observation},
    reporting::{reconstruct, Reporter, ReportPolicy},
};

// Mirror of the firmware parameters in src/telemetry.rs. This example is
// host-only (the firmware crate does not build for the host target), so the
// values are duplicated here on purpose, to keep them in sync.
const QUANT_STEP_DEGC: f64 = 0.05;
const PERIODIC_PERIOD: usize = 10;
const DELTA_TOLERANCE_DEGC: f64 = 0.1;
const PREDICT_ORDER: usize = 4;
const PREDICT_LEARNING_RATE: f64 = 0.5;
const PREDICT_TOLERANCE_DEGC: f64 = 0.1;

/// Mismatch rows printed in full before the report switches to a count.
const MAX_REPORTED_MISMATCHES: usize = 5;

/// One parsed trace row: the raw reading plus, for current firmware
/// traces, the device-printed diagnostic columns.
struct TraceRow {
    temperature_c: f64,
    device: Option<DeviceColumns>,
}

/// Device-printed diagnostic columns of one row, kept as text so the
/// comparison can be made on the printed characters themselves.
struct DeviceColumns {
    quantized: String,
    prediction: String,
    error: String,
    tx: [bool; 3],
    counts: [u64; 3],
}

struct ParsedTrace {
    rows: Vec<TraceRow>,
    comments: usize,
    invalid: usize,
    junk: usize,
    malformed: usize,
}

fn parse_trace(text: &str) -> ParsedTrace {
    let mut parsed = ParsedTrace {
        rows: Vec::new(),
        comments: 0,
        invalid: 0,
        junk: 0,
        malformed: 0,
    };
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with("# t_ms") {
            // Data header: The firmware prints it at every boot. A repeated
            // header means the board was reset during the capture. Earlier
            // rows belong to the previous run and cannot align with the
            // boot-cumulative diagnostics, so the replay keeps only the
            // rows after the last header.
            parsed.rows.clear();
            parsed.comments += 1;
            continue;
        }
        if line.is_empty() || line.starts_with('#') {
            parsed.comments += 1;
            continue;
        }
        let columns: Vec<&str> = line.split(',').map(str::trim).collect();
        if columns.len() < 4 {
            parsed.invalid += 1;
            continue;
        }
        let Ok(temperature_c) = columns[2].parse::<f64>() else {
            parsed.invalid += 1;
            continue;
        };
        // Data rows have exactly 4 columns (legacy format and invalid
        // markers) or exactly 13 (current format with diagnostics). Anything
        // else is a mid-line fragment, e.g. the merge a resumed stream can
        // deliver or a capture cut off mid-line. Such a fragment could
        // otherwise fake an observation with plausible-looking columns.
        if columns.len() != 4 && columns.len() != 13 {
            parsed.junk += 1;
            continue;
        }
        let device = match parse_device_columns(&columns) {
            Some(device) => Some(device),
            None if columns.len() >= 13 => {
                parsed.malformed += 1;
                None
            }
            None => None,
        };
        parsed.rows.push(TraceRow {
            temperature_c,
            device,
        });
    }
    parsed
}

fn parse_device_columns(columns: &[&str]) -> Option<DeviceColumns> {
    if columns.len() < 13 {
        return None;
    }
    Some(DeviceColumns {
        quantized: columns[4].to_owned(),
        prediction: columns[5].to_owned(),
        error: columns[6].to_owned(),
        tx: [
            parse_flag(columns[7])?,
            parse_flag(columns[8])?,
            parse_flag(columns[9])?,
        ],
        counts: [
            columns[10].parse::<u64>().ok()?,
            columns[11].parse::<u64>().ok()?,
            columns[12].parse::<u64>().ok()?,
        ],
    })
}

fn parse_flag(text: &str) -> Option<bool> {
    match text {
        "0" => Some(false),
        "1" => Some(true),
        _ => None,
    }
}

fn main() {
    let text = match std::env::args().nth(1) {
        Some(path) => std::fs::read_to_string(&path)
            .unwrap_or_else(|error| {
                eprintln!("cannot read {path}: {error}");
                exit(2);
            }),
        None => {
            let mut text = String::new();
            io::stdin()
                .read_to_string(&mut text)
                .expect("read trace from stdin");
            text
        }
    };
    let parsed = parse_trace(&text);
    if parsed.rows.is_empty() {
        eprintln!("no data rows found in the trace");
        exit(2);
    }
    println!(
        "trace: {} data rows; skipped: {} invalid readings, {} comment/blank lines",
        parsed.rows.len(),
        parsed.invalid,
        parsed.comments
    );
    if parsed.junk > 0 {
        println!(
            "  ({} lines skipped as mid-line fragments: neither 4 nor 13 columns)",
            parsed.junk
        );
    }
    if parsed.malformed > 0 {
        println!(
            "  ({} rows carried unparseable diagnostics; replayed without comparison)",
            parsed.malformed
        );
    }

    let predictive_policy = ReportPolicy::Predictive {
        order: PREDICT_ORDER,
        learning_rate: PREDICT_LEARNING_RATE,
        tolerance: PREDICT_TOLERANCE_DEGC,
    };
    let mut periodic = Reporter::new(ReportPolicy::Periodic {
        period: PERIODIC_PERIOD,
    })
    .unwrap();
    let mut delta = Reporter::new(ReportPolicy::SendOnDelta {
        tolerance: DELTA_TOLERANCE_DEGC,
    })
    .unwrap();
    let mut predictive = Reporter::new(predictive_policy.clone()).unwrap();

    let mut samples = Vec::with_capacity(parsed.rows.len());
    let mut transmitted = Vec::new();
    let mut compared = 0usize;
    let mut mismatches = 0usize;
    for (position, row) in parsed.rows.iter().enumerate() {
        let sample = quantize(row.temperature_c, QUANT_STEP_DEGC).unwrap();
        let observation = Observation {
            index: position as u64,
            sample,
        };
        let prediction = predictive.predictor().unwrap().predict();
        let error = sample - prediction;
        let tx_periodic = periodic.consider(&observation).unwrap();
        let tx_delta = delta.consider(&observation).unwrap();
        let tx_predictive = predictive.consider(&observation).unwrap();
        samples.push(sample);
        if tx_predictive {
            transmitted.push(observation);
        }

        let Some(device) = &row.device else {
            continue;
        };
        compared += 1;
        let mut row_mismatches: Vec<String> = Vec::new();
        if format!("{sample:.2}") != device.quantized {
            row_mismatches.push(format!(
                "temp_q: device {} host {sample:.2}",
                device.quantized
            ));
        }
        if format!("{prediction:.6}") != device.prediction {
            row_mismatches.push(format!(
                "pred: device {} host {prediction:.6}",
                device.prediction
            ));
        }
        if format!("{error:.6}") != device.error {
            row_mismatches.push(format!("err: device {} host {error:.6}", device.error));
        }
        let flags = [
            ("tx_p", tx_periodic, device.tx[0]),
            ("tx_d", tx_delta, device.tx[1]),
            ("tx_x", tx_predictive, device.tx[2]),
        ];
        for (name, expected, actual) in flags {
            if expected != actual {
                row_mismatches.push(format!(
                    "{name}: device {} host {}",
                    actual as u8, expected as u8
                ));
            }
        }
        let counts = [
            ("n_p", periodic.transmitted(), device.counts[0]),
            ("n_d", delta.transmitted(), device.counts[1]),
            ("n_x", predictive.transmitted(), device.counts[2]),
        ];
        for (name, expected, actual) in counts {
            if expected != actual {
                row_mismatches.push(format!("{name}: device {actual} host {expected}"));
            }
        }
        if !row_mismatches.is_empty() {
            mismatches += 1;
            if mismatches <= MAX_REPORTED_MISMATCHES {
                println!("mismatch at observation index {position}:");
                for mismatch in &row_mismatches {
                    println!("  {mismatch}");
                }
            }
        }
    }

    println!();
    if compared > 0 && mismatches == 0 {
        println!(
            "device/host comparison: {compared} rows, exact agreement on all diagnostic columns"
        );
    } else if compared > 0 {
        println!(
            "device/host comparison: {mismatches} of {compared} rows disagree \
             (first {MAX_REPORTED_MISMATCHES} shown)"
        );
    } else {
        println!("device/host comparison: no rows with diagnostic columns to compare");
    }

    println!();
    println!(
        "quantized stream: {} observations at quantization step {QUANT_STEP_DEGC} degC",
        samples.len()
    );
    // Count-based estimators take orderable symbols; quantized samples are
    // exact multiples of the quantization step, so the integer quantization
    // level index is a faithful symbol encoding (f64 itself is not Ord).
    let symbols: Vec<i64> = samples
        .iter()
        .map(|&sample| (sample / QUANT_STEP_DEGC).round() as i64)
        .collect();
    let marginal = entropy(&symbols).unwrap();
    let distinct = symbols
        .iter()
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    println!(
        "  marginal entropy H(X) = {marginal:.4} bits/symbol over {distinct} distinct symbols"
    );
    if samples.len() >= 2 {
        let next = &symbols[1..];
        let current = &symbols[..symbols.len() - 1];
        let conditional = conditional_entropy(next, current).unwrap();
        let information = mutual_information(next, current).unwrap();
        println!(
            "  one-step conditional entropy H(X_t+1 | X_t) = {conditional:.4} bits"
        );
        println!(
            "  mutual information I(X_t+1 ; X_t) = {information:.4} bits \
             (active information storage at history one)"
        );
    }
    let total = samples.len();
    for (name, count) in [
        ("periodic", periodic.transmitted()),
        ("send-on-delta", delta.transmitted()),
        ("predictive", predictive.transmitted()),
    ] {
        let share = 100.0 * count as f64 / total as f64;
        println!("  {name}: {count}/{total} transmitted ({share:.1}%)");
    }
    let reconstruction = reconstruct(&transmitted, total, &predictive_policy).unwrap();
    let mut squared = 0.0;
    let mut max_error = 0.0f64;
    for (position, &actual) in samples.iter().enumerate() {
        let error = (actual - reconstruction[position].sample).abs();
        squared += error * error;
        if error > max_error {
            max_error = error;
        }
    }
    let rmse = (squared / total as f64).sqrt();
    println!(
        "  predictive reconstruction from the transmitted subset alone: \
         RMSE {rmse:.4} degC, max error {max_error:.4} degC (tolerance {PREDICT_TOLERANCE_DEGC})"
    );
    println!();
    println!("Both sides of the comparison run the same causal pipeline on IEEE-754 f64: the");
    println!("firmware as it sampled, the host from the raw column alone. Exact agreement is");
    println!("what the synchronized-replay property predicts. Any disagreement localizes a");
    println!("divergence between the firmware's live trajectory and the host re-derivation.");
    println!("The predictive twin's prediction is the only one a receiver could reproduce: it");
    println!("advances with the actual sample on a transmission and with its own prediction on");
    println!("every skip. The entropy figures are empirical plug-in estimates on the quantized");
    println!("grid; short traces illustrate the workflow and are not population estimates.");
}
