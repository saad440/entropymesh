//! Exact controls for the reporting policies. The transmitted subsets and
//! reconstructions below are hand-traced on deterministic inputs, and the
//! predictive controls rely on identity of the sender and receiver
//! trajectories rather than on tolerances.

use std::f64::consts::TAU;

use entropymesh_core::{
    observations::{quantized_observations, Observation},
    reporting::{reconstruct, Reporter, ReportPolicy},
    CoreError,
};

fn observation(index: u64, sample: f64) -> Observation {
    Observation { index, sample }
}

#[test]
fn periodic_policy_transmits_first_and_every_nth() {
    let mut reporter = Reporter::new(ReportPolicy::Periodic { period: 3 }).unwrap();
    let mut transmitted = Vec::new();
    for index in 0..9u64 {
        let observation = observation(index, f64::from(index as u8) + 1.0);
        if reporter.consider(&observation).unwrap() {
            transmitted.push(observation);
        }
    }
    let indices: Vec<u64> = transmitted.iter().map(|o| o.index).collect();
    assert_eq!(indices, [0, 3, 6]);
    assert_eq!(reporter.considered(), 9);
    assert_eq!(reporter.transmitted(), 3);
}

#[test]
fn periodic_reconstruction_holds_the_last_transmitted_sample() {
    let transmitted = vec![
        observation(0, 1.0),
        observation(3, 4.0),
        observation(6, 7.0),
    ];
    let policy = ReportPolicy::Periodic { period: 3 };
    let stream = reconstruct(&transmitted, 9, &policy).unwrap();
    let samples: Vec<f64> = stream.iter().map(|o| o.sample).collect();
    assert_eq!(samples, [1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 7.0, 7.0, 7.0]);
    let indices: Vec<u64> = stream.iter().map(|o| o.index).collect();
    assert_eq!(indices, (0..9).collect::<Vec<u64>>());
}

#[test]
fn send_on_delta_transmits_on_exceeding_changes() {
    // Hand trace with tolerance 0.5: transmit at 0 (anchor), skip 0.4,
    // transmit at 0.9 (|0.9 - 0| > 0.5), skip 1.0, transmit at 1.6 and 2.2.
    let samples = [0.0, 0.4, 0.9, 1.0, 1.6, 2.2];
    let mut reporter = Reporter::new(ReportPolicy::SendOnDelta { tolerance: 0.5 }).unwrap();
    let mut transmitted = Vec::new();
    for (index, &sample) in samples.iter().enumerate() {
        let observation = observation(index as u64, sample);
        if reporter.consider(&observation).unwrap() {
            transmitted.push(observation);
        }
    }
    let indices: Vec<u64> = transmitted.iter().map(|o| o.index).collect();
    assert_eq!(indices, [0, 2, 4, 5]);
    let policy = ReportPolicy::SendOnDelta { tolerance: 0.5 };
    let stream = reconstruct(&transmitted, samples.len(), &policy).unwrap();
    let reconstructed: Vec<f64> = stream.iter().map(|o| o.sample).collect();
    assert_eq!(reconstructed, [0.0, 0.0, 0.9, 0.9, 1.6, 2.2]);
}

#[test]
fn predictive_policy_keeps_sender_and_receiver_identical() {
    // The receiver twin is built from the policy parameters alone. Driving
    // it through the same receive rule must reproduce the sender predictor
    // exactly, and every reconstruction error must sit within the
    // tolerance by construction (transmit happens exactly when the error
    // strictly exceeds it).
    const LENGTH: usize = 64;
    const PERIOD: f64 = 16.0;
    const AMPLITUDE: f64 = 4.0;
    const STEP: f64 = 0.5;
    const ORDER: usize = 4;
    const LEARNING_RATE: f64 = 0.03125; // 2^-5, stable for this fixture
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
    let mut reporter = Reporter::new(policy.clone()).unwrap();
    let mut transmitted = Vec::new();
    for observation in &observations {
        if reporter.consider(observation).unwrap() {
            transmitted.push(*observation);
        }
    }
    assert_eq!(transmitted[0].index, 0);
    assert!(
        transmitted.len() < observations.len(),
        "the predictive policy should skip once the twin has locked on"
    );

    // Receiver-side replay from the transmitted subset alone.
    let mut twin = entropymesh_core::predictor::LmsPredictor::new(ORDER, LEARNING_RATE).unwrap();
    let mut reconstruction = Vec::with_capacity(LENGTH);
    let mut next = 0;
    for (index, observation) in observations.iter().enumerate() {
        if next < transmitted.len() && transmitted[next].index == index as u64 {
            twin.observe(observation.sample).unwrap();
            reconstruction.push(observation.sample);
            next += 1;
        } else {
            let prediction = twin.predict();
            twin.observe(prediction).unwrap();
            reconstruction.push(prediction);
        }
    }
    assert_eq!(reporter.predictor().unwrap().weights(), twin.weights());

    for (position, &reconstruction) in reconstruction.iter().enumerate() {
        let error = (observations[position].sample - reconstruction).abs();
        assert!(
            error <= TOLERANCE,
            "index {position}: reconstruction error {error} exceeds tolerance {TOLERANCE}"
        );
    }
}

#[test]
fn reconstruct_matches_the_manual_receiver_replay() {
    // The library reconstruction must be exactly the manual twin replay of
    // the previous test, bit for bit.
    const LENGTH: usize = 48;
    const PERIOD: f64 = 16.0;
    const AMPLITUDE: f64 = 4.0;
    const STEP: f64 = 0.5;
    const ORDER: usize = 4;
    const LEARNING_RATE: f64 = 0.03125;
    const TOLERANCE: f64 = 0.5;
    let raw: Vec<f64> = (0..LENGTH)
        .map(|t| AMPLITUDE * (TAU * t as f64 / PERIOD).sin())
        .collect();
    let observations = quantized_observations(&raw, STEP).unwrap();
    let policy = ReportPolicy::Predictive {
        order: ORDER,
        learning_rate: LEARNING_RATE,
        tolerance: TOLERANCE,
    };
    let mut reporter = Reporter::new(policy.clone()).unwrap();
    let mut transmitted = Vec::new();
    for observation in &observations {
        if reporter.consider(observation).unwrap() {
            transmitted.push(*observation);
        }
    }
    let library = reconstruct(&transmitted, LENGTH, &policy).unwrap();
    let mut twin = entropymesh_core::predictor::LmsPredictor::new(ORDER, LEARNING_RATE).unwrap();
    let mut next = 0;
    for (index, observation) in observations.iter().enumerate() {
        let sample = if next < transmitted.len() && transmitted[next].index == index as u64 {
            next += 1;
            observation.sample
        } else {
            let prediction = twin.predict();
            twin.observe(prediction).unwrap();
            prediction
        };
        // The twin must see each sample exactly once, in order.
        if next > 0 && next <= transmitted.len() && transmitted[next - 1].index == index as u64 {
            twin.observe(observation.sample).unwrap();
        }
        assert_eq!(library[index].sample, sample);
    }
}

#[test]
fn invalid_policy_configuration_is_rejected() {
    assert!(matches!(
        Reporter::new(ReportPolicy::Periodic { period: 0 }),
        Err(CoreError::InvalidPeriod { period: 0 })
    ));
    assert!(matches!(
        Reporter::new(ReportPolicy::SendOnDelta { tolerance: 0.0 }),
        Err(CoreError::InvalidParameter {
            name: "tolerance",
            value: 0.0
        })
    ));
    assert!(matches!(
        Reporter::new(ReportPolicy::SendOnDelta {
            tolerance: f64::NAN
        }),
        Err(CoreError::InvalidParameter { name: "tolerance", .. })
    ));
    assert!(matches!(
        Reporter::new(ReportPolicy::Predictive {
            order: 0,
            learning_rate: 0.5,
            tolerance: 1.0
        }),
        Err(CoreError::InvalidOrder { order: 0 })
    ));
    assert!(matches!(
        Reporter::new(ReportPolicy::Predictive {
            order: 2,
            learning_rate: 2.5,
            tolerance: 1.0
        }),
        Err(CoreError::InvalidLearningRate { value: 2.5 })
    ));
    assert!(matches!(
        Reporter::new(ReportPolicy::Predictive {
            order: 2,
            learning_rate: 0.5,
            tolerance: -1.0
        }),
        Err(CoreError::InvalidParameter {
            name: "tolerance",
            ..
        })
    ));
}

#[test]
fn reconstruction_validates_the_transmitted_subset() {
    let policy = ReportPolicy::Periodic { period: 3 };
    assert_eq!(reconstruct(&[], 0, &policy), Err(CoreError::EmptyInput));
    assert_eq!(
        reconstruct(&[observation(1, 2.0)], 4, &policy),
        Err(CoreError::InvalidIndex {
            index: 1,
            stream_len: 4
        })
    );
    assert_eq!(
        reconstruct(
            &[observation(0, 2.0), observation(0, 3.0)],
            4,
            &policy
        ),
        Err(CoreError::InvalidIndex {
            index: 0,
            stream_len: 4
        })
    );
    assert_eq!(
        reconstruct(&[observation(4, 2.0)], 4, &policy),
        Err(CoreError::InvalidIndex {
            index: 4,
            stream_len: 4
        })
    );
}
