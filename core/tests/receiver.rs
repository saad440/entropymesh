//! Online reconstruction feed controls: bit-exact agreement with the
//! offline reconstruction on a lossless link, twin identity with the
//! sender across losses, and restart resynchronization from ground
//! truth. The predictive twin identity is the invariant the live
//! receiver must preserve; the offline `reconstruct` pass serves as the
//! reference implementation.

use entropymesh_core::{
    observations::{quantize, Observation},
    packets::{AcceptOutcome, Frame},
    predictor::LmsPredictor,
    receiver::ReceiverFeed,
    reporting::{reconstruct, Reporter, ReportPolicy},
    CoreError,
};

const STEP: f64 = 0.05;
const ORDER: usize = 2;
const RATE: f64 = 0.5;
const TOLERANCE: f64 = 0.1;
const SENDER: u16 = 1;
const EPOCH: u32 = 7;

/// Deterministic gentle waveform, snapped to the quantization grid.
fn fixture(len: usize) -> Vec<f64> {
    (0..len)
        .map(|i| quantize(4.0 + (i as f64 * 0.7).sin() * 2.0, STEP).unwrap())
        .collect()
}

fn level_of(sample: f64) -> i32 {
    (sample / STEP).round() as i32
}

/// Frame the sender would put on the air for a transmitted observation:
/// the first transmission of an epoch is a keyframe, the rest samples.
fn sender_frame(epoch: u32, seq: u32, sample: f64, transmitted_so_far: usize) -> Frame {
    let level = level_of(sample);
    if transmitted_so_far == 0 {
        Frame::keyframe(SENDER, 0, epoch, seq, level)
    } else {
        Frame::sample(SENDER, 0, epoch, seq, level)
    }
}

#[test]
fn feed_matches_offline_reconstruction_without_loss() {
    let policy = ReportPolicy::Predictive {
        order: ORDER,
        learning_rate: RATE,
        tolerance: TOLERANCE,
    };
    let mut sender = Reporter::new(policy.clone()).unwrap();
    let mut feed = ReceiverFeed::new(policy.clone()).unwrap();
    feed.bind_stream(SENDER, 0);

    let samples = fixture(40);
    let mut transmitted: Vec<Observation> = Vec::new();
    let mut seen: Vec<(u64, f64)> = Vec::new();
    for (index, &sample) in samples.iter().enumerate() {
        let observation = Observation {
            index: index as u64,
            sample,
        };
        if sender.consider(&observation).unwrap() {
            let frame =
                sender_frame(EPOCH, index as u32, sample, transmitted.len());
            transmitted.push(observation);
            let outcome = feed.offer(&frame, STEP).unwrap();
            assert!(matches!(
                outcome,
                AcceptOutcome::Accepted {
                    keyframe: false,
                    restart: false,
                    ..
                } | AcceptOutcome::Accepted {
                    keyframe: true,
                    restart: false,
                    ..
                }
            ));
            let reconstruction = feed.reconstruction().unwrap();
            assert_eq!(reconstruction.index, index as u64);
            seen.push((reconstruction.index, reconstruction.sample));
        }
    }

    // Bit-exact agreement with the offline reconstruction of the same
    // transmitted subset.
    let offline = reconstruct(&transmitted, samples.len(), &policy).unwrap();
    for (index, sample) in seen {
        assert_eq!(sample.to_bits(), offline[index as usize].sample.to_bits());
    }
    // And the twins agree bit-for-bit at the end of the stream.
    assert_eq!(
        feed.twin_prediction().unwrap().to_bits(),
        sender.predictor().unwrap().predict().to_bits()
    );
}

#[test]
fn feed_received_values_stay_exact_across_losses() {
    let policy = ReportPolicy::Predictive {
        order: ORDER,
        learning_rate: RATE,
        tolerance: TOLERANCE,
    };
    let mut sender = Reporter::new(policy.clone()).unwrap();
    let mut feed = ReceiverFeed::new(ReportPolicy::Predictive {
        order: ORDER,
        learning_rate: RATE,
        tolerance: TOLERANCE,
    })
    .unwrap();
    feed.bind_stream(SENDER, 0);

    let samples = fixture(40);
    // Frames the radio will silently drop: a suppression gap (nothing was
    // transmitted) and two lost transmissions.
    let lost: [u32; 3] = [5, 12, 13];
    let mut transmitted_count = 0usize;
    let mut diverged_seen = false;
    let mut last_seq = 0u32;

    for (index, &sample) in samples.iter().enumerate() {
        let observation = Observation {
            index: index as u64,
            sample,
        };
        if !sender.consider(&observation).unwrap() {
            continue;
        }
        let seq = index as u32;
        let frame = sender_frame(EPOCH, seq, sample, transmitted_count);
        transmitted_count += 1;
        last_seq = seq;
        if lost.contains(&seq) {
            // Lost on air: the receiver never sees this frame. The sender
            // twin has absorbed the actual sample where the receiver will
            // replay its own prediction, so the twins diverge from here
            // until the next resynchronizing keyframe (documented in the
            // module docs; bounded by the sender's keyframe interval).
            continue;
        }
        feed.offer(&frame, STEP).unwrap();

        // Reconstruction is exactly the received reading, loss or not.
        let reconstruction = feed.reconstruction().unwrap();
        assert_eq!(reconstruction.index, seq as u64);
        assert_eq!(reconstruction.sample.to_bits(), sample.to_bits());
        // Between lost transmissions the twins still agree (the gap was
        // replayed identically); once a transmitted frame has been lost,
        // the divergence is visible in the next-round predictions.
        let sender_bits = sender.predictor().unwrap().predict().to_bits();
        let feed_bits = feed.twin_prediction().unwrap().to_bits();
        if lost.iter().any(|&l| l < seq) {
            diverged_seen |= sender_bits != feed_bits;
        } else {
            assert_eq!(sender_bits, feed_bits);
        }
    }
    assert!(diverged_seen, "a lost transmitted frame must be visible");
    // The session counted every round without a received frame —
    // policy suppression and radio loss mixed, as documented: all
    // sequence numbers from 0 to the last accepted one, minus the frames
    // that did arrive.
    let accepted = transmitted_count - lost.len();
    let expected_lost = last_seq + 1 - accepted as u32;
    assert_eq!(feed.session().stats().lost, expected_lost as u64);
}

#[test]
fn feed_resets_twin_on_sender_restart() {
    let policy = ReportPolicy::Predictive {
        order: ORDER,
        learning_rate: RATE,
        tolerance: TOLERANCE,
    };
    let mut sender = Reporter::new(policy.clone()).unwrap();
    let mut feed = ReceiverFeed::new(policy).unwrap();
    feed.bind_stream(SENDER, 0);

    // First boot, epoch 7.
    for (index, &sample) in fixture(12).iter().enumerate() {
        let observation = Observation {
            index: index as u64,
            sample,
        };
        if sender.consider(&observation).unwrap() {
            feed.offer(
                &sender_frame(EPOCH, index as u32, sample, 0),
                STEP,
            )
            .unwrap();
        }
    }

    // The sender restarts: fresh twin, fresh epoch, sequence restarts.
    let mut sender = Reporter::new(ReportPolicy::Predictive {
        order: ORDER,
        learning_rate: RATE,
        tolerance: TOLERANCE,
    })
    .unwrap();
    let new_epoch = EPOCH + 1;
    let samples = fixture(30);
    let mut transmitted_count = 0usize;
    let mut restart_seen = false;
    for (index, &sample) in samples.iter().enumerate() {
        let observation = Observation {
            index: index as u64,
            sample,
        };
        if !sender.consider(&observation).unwrap() {
            continue;
        }
        let seq = index as u32;
        let frame = sender_frame(new_epoch, seq, sample, transmitted_count);
        transmitted_count += 1;
        let outcome = feed.offer(&frame, STEP).unwrap();
        if !restart_seen {
            // The first frame of the new epoch is a resynchronizing
            // keyframe; the twin must reset to the fresh sender state.
            assert!(matches!(
                outcome,
                AcceptOutcome::Accepted {
                    keyframe: true,
                    restart: true,
                    gap: 0,
                }
            ));
            restart_seen = true;
        }
        assert_eq!(
            feed.twin_prediction().unwrap().to_bits(),
            sender.predictor().unwrap().predict().to_bits()
        );
    }
    assert!(restart_seen);
    let stats = feed.session().stats();
    assert_eq!(stats.restarts, 1);
}

#[test]
fn hold_policy_reconstruction_tracks_accepted_frames_only() {
    let policy = ReportPolicy::Periodic { period: 4 };
    let mut sender = Reporter::new(policy.clone()).unwrap();
    let mut feed = ReceiverFeed::new(policy).unwrap();
    feed.bind_stream(SENDER, 0);

    // Periodic period 4 over 12 rounds: transmissions at rounds 0, 4, 8.
    let samples = fixture(12);
    let mut transmitted: Vec<(u32, f64)> = Vec::new();
    for (index, &sample) in samples.iter().enumerate() {
        let observation = Observation {
            index: index as u64,
            sample,
        };
        if sender.consider(&observation).unwrap() {
            transmitted.push((index as u32, sample));
        }
    }
    assert_eq!(transmitted.len(), 3);

    // Round 4's frame is lost on air. Under a hold policy the shown value
    // simply stays at the last accepted reading, and the skipped rounds
    // are counted as rounds without a received frame.
    for &(seq, sample) in transmitted.iter() {
        if seq == 4 {
            continue; // lost before feeding
        }
        let frame = sender_frame(EPOCH, seq, sample, 0);
        feed.offer(&frame, STEP).unwrap();
        let reconstruction = feed.reconstruction().unwrap();
        assert_eq!(reconstruction.index, seq as u64);
        assert_eq!(reconstruction.sample.to_bits(), sample.to_bits());
    }
    let reconstruction = feed.reconstruction().unwrap();
    assert_eq!(reconstruction.index, 8);
    assert_eq!(feed.session().stats().lost, 7); // rounds 1..=7
}

#[test]
fn feed_is_silent_before_first_keyframe() {
    let mut feed = ReceiverFeed::new(ReportPolicy::SendOnDelta {
        tolerance: TOLERANCE,
    })
    .unwrap();
    feed.bind_stream(SENDER, 0);

    let outcome = feed
        .offer(&Frame::sample(SENDER, 0, 7, 0, -3), STEP)
        .unwrap();
    assert_eq!(outcome, AcceptOutcome::AwaitingKeyframe);
    assert!(feed.reconstruction().is_none());

    feed.offer(&Frame::keyframe(SENDER, 0, 7, 0, -3), STEP)
        .unwrap();
    let reconstruction = feed.reconstruction().unwrap();
    assert_eq!(
        reconstruction.sample.to_bits(),
        (-3_f64 * STEP).to_bits()
    );
}

#[test]
fn feed_rejects_bad_step_without_state_change() {
    let mut feed = ReceiverFeed::new(ReportPolicy::Periodic { period: 4 }).unwrap();
    feed.bind_stream(SENDER, 0);
    let frames_before = feed.session().stats().frames;

    let error = feed
        .offer(&Frame::keyframe(SENDER, 0, 7, 0, 4), 0.0)
        .unwrap_err();
    assert!(matches!(
        error,
        CoreError::InvalidParameter { name: "quantization step", .. }
    ));
    assert_eq!(feed.session().stats().frames, frames_before);
    assert!(feed.reconstruction().is_none());

    // A valid offer afterwards behaves as if nothing had happened.
    let outcome = feed
        .offer(&Frame::keyframe(SENDER, 0, 7, 0, 4), STEP)
        .unwrap();
    assert!(matches!(
        outcome,
        AcceptOutcome::Accepted { keyframe: true, .. }
    ));
}

#[test]
fn feed_rejects_malformed_policy_at_construction() {
    let error = ReceiverFeed::new(ReportPolicy::Periodic { period: 0 })
        .unwrap_err();
    assert!(matches!(error, CoreError::InvalidPeriod { period: 0 }));
}

#[test]
fn feed_duplicate_frames_change_nothing() {
    let mut feed = ReceiverFeed::new(ReportPolicy::Periodic { period: 4 }).unwrap();
    feed.bind_stream(SENDER, 0);
    feed.offer(&Frame::keyframe(SENDER, 0, 7, 0, 4), STEP).unwrap();
    let before = feed.reconstruction().unwrap();

    let outcome = feed
        .offer(&Frame::sample(SENDER, 0, 7, 0, 4), STEP)
        .unwrap();
    assert_eq!(outcome, AcceptOutcome::Duplicate);
    let after = feed.reconstruction().unwrap();
    assert_eq!(after.index, before.index);
    assert_eq!(after.sample.to_bits(), before.sample.to_bits());
}

#[test]
fn feed_ignores_frames_of_other_channels() {
    let mut feed = ReceiverFeed::new(ReportPolicy::Periodic { period: 4 }).unwrap();
    feed.bind_stream(SENDER, 0);

    // The feed is bound to channel 0; channel 1 is a different stream
    // with its own receiver feed.
    assert_eq!(
        feed.offer(&Frame::keyframe(SENDER, 1, 7, 0, 4), STEP)
            .unwrap(),
        AcceptOutcome::ForeignPeer {
            sender: SENDER,
            channel: 1,
        }
    );
    assert!(feed.reconstruction().is_none());

    feed.offer(&Frame::keyframe(SENDER, 0, 7, 0, 4), STEP)
        .unwrap();
    assert!(feed.reconstruction().is_some());
}

#[test]
fn feed_matches_sender_twin_across_heartbeat_keyframes() {
    let policy = ReportPolicy::Predictive {
        order: ORDER,
        learning_rate: RATE,
        tolerance: TOLERANCE,
    };
    let mut sender = Reporter::new(policy.clone()).unwrap();
    let mut feed = ReceiverFeed::new(policy.clone()).unwrap();
    feed.bind_stream(SENDER, 0);

    let samples = fixture(200);
    const HEARTBEAT: u64 = 10;
    let mut since_keyframe = HEARTBEAT; // first round emits the opening keyframe
    let mut keyframes = 0;
    let mut samples_sent = 0;
    for (index, &sample) in samples.iter().enumerate() {
        let observation = Observation {
            index: index as u64,
            sample,
        };
        let keyframe_due = since_keyframe >= HEARTBEAT;
        let transmitted = if keyframe_due {
            // The firmware emits a keyframe on this round even if the
            // policy would suppress it, so the sender twin absorbs the
            // actual sample (`consider_transmit`).
            sender.consider_transmit(&observation).unwrap()
        } else {
            sender.consider(&observation).unwrap()
        };
        if keyframe_due || transmitted {
            let frame = if keyframe_due {
                keyframes += 1;
                Frame::keyframe(SENDER, 0, EPOCH, index as u32, level_of(sample))
            } else {
                samples_sent += 1;
                Frame::sample(SENDER, 0, EPOCH, index as u32, level_of(sample))
            };
            feed.offer(&frame, STEP).unwrap();
            // The invariant the live link depends on: after every received
            // frame the receiver twin is bit-identical to the sender twin,
            // including across keyframes emitted on rounds the policy
            // itself would have suppressed.
            assert_eq!(
                feed.twin_prediction(),
                sender.predictor().map(LmsPredictor::predict),
                "twin prediction diverged at index {index}"
            );
            let reconstruction = feed.reconstruction().unwrap();
            assert_eq!(reconstruction.index, index as u64);
            assert_eq!(reconstruction.sample.to_bits(), sample.to_bits());
        }
        if keyframe_due {
            since_keyframe = 0;
        } else {
            // Only keyframes restart the heartbeat countdown: ordinary
            // sample frames do not postpone the next heartbeat.
            since_keyframe += 1;
        }
    }
    assert!(keyframes > 1, "test must cover mid-epoch heartbeats");
    assert!(samples_sent > 0, "test must cover policy samples");
}
