//! Round-trip, layout and session-ordering controls for the wire frames.
//! Every acceptance rule of the receiver session is exercised against a
//! known outcome, and loss/restart evidence is compared against counted
//! statistics.

use entropymesh_core::{
    observations::quantize,
    packets::{
        AcceptOutcome, Frame, FrameKind, MeshOutcome, ReceiverMesh, ReceiverSession, FRAME_LEN,
        FRAME_MAGIC, PROTOCOL_VERSION,
    },
    CoreError,
};

const STEP: f64 = 0.05;

#[test]
fn round_trip_preserves_all_fields_for_both_kinds() {
    for (kind, frame) in [
        (FrameKind::Keyframe, Frame::keyframe(0x1234, 0, 7, 0, -3)),
        (FrameKind::Sample, Frame::sample(0xABCD, 0, 42, 9, 120)),
    ] {
        let mut buf = [0u8; FRAME_LEN];
        frame.encode(&mut buf).unwrap();
        assert_eq!(Frame::decode(&buf).unwrap(), frame);
        assert_eq!(Frame::decode(&buf).unwrap().kind, kind);
    }
}

#[test]
fn round_trip_preserves_extreme_field_values() {
    let frame = Frame::sample(
        u16::MAX,
        0,
        u32::MAX,
        u32::MAX,
        -1, // halfway between i32::MIN and zero keeps the level readable
    );
    let mut buf = [0u8; FRAME_LEN];
    frame.encode(&mut buf).unwrap();
    assert_eq!(Frame::decode(&buf).unwrap(), frame);

    let min_level = Frame::keyframe(0, 0, 0, 0, i32::MIN);
    min_level.encode(&mut buf).unwrap();
    assert_eq!(Frame::decode(&buf).unwrap(), min_level);

    let max_level = Frame::keyframe(0, 0, 0, 0, i32::MAX);
    max_level.encode(&mut buf).unwrap();
    assert_eq!(Frame::decode(&buf).unwrap(), max_level);
}

#[test]
fn encoded_layout_is_exact() {
    // Fields are little-endian at fixed offsets: magic, version, kind,
    // channel, sender, epoch, sequence, level.
    let frame = Frame::sample(0x0102, 0x03, 0x0708090A, 0x0B0C0D0E, 0x11223344);
    let mut buf = [0u8; FRAME_LEN];
    frame.encode(&mut buf).unwrap();
    assert_eq!(&buf[0..2], &FRAME_MAGIC);
    assert_eq!(buf[2], PROTOCOL_VERSION);
    assert_eq!(buf[3], 1); // Sample
    assert_eq!(buf[4], 0x03); // channel
    assert_eq!(&buf[5..7], &[0x02, 0x01]);
    assert_eq!(&buf[7..11], &[0x0A, 0x09, 0x08, 0x07]);
    assert_eq!(&buf[11..15], &[0x0E, 0x0D, 0x0C, 0x0B]);
    assert_eq!(&buf[15..19], &[0x44, 0x33, 0x22, 0x11]);
}

#[test]
fn decode_rejects_wrong_buffer_lengths() {
    let mut buf = [0u8; FRAME_LEN];
    Frame::sample(1, 0, 1, 1, 0).encode(&mut buf).unwrap();

    let short = Frame::decode(&buf[..FRAME_LEN - 1]).unwrap_err();
    assert_eq!(
        short,
        CoreError::InvalidFrameLength {
            expected: FRAME_LEN,
            actual: FRAME_LEN - 1,
        }
    );

    let mut long = [0u8; FRAME_LEN + 1];
    long[..FRAME_LEN].copy_from_slice(&buf);
    assert_eq!(
        Frame::decode(&long).unwrap_err(),
        CoreError::InvalidFrameLength {
            expected: FRAME_LEN,
            actual: FRAME_LEN + 1,
        }
    );
}

#[test]
fn decode_rejects_foreign_magic_version_and_kind() {
    let mut buf = [0u8; FRAME_LEN];
    Frame::sample(1, 0, 1, 1, 0).encode(&mut buf).unwrap();

    let mut bad_magic = buf;
    bad_magic[0] = 0x00;
    assert_eq!(
        Frame::decode(&bad_magic).unwrap_err(),
        CoreError::UnknownFrameMagic { magic: [0x00, 0x4D] }
    );

    let mut bad_version = buf;
    bad_version[2] = PROTOCOL_VERSION + 1;
    assert_eq!(
        Frame::decode(&bad_version).unwrap_err(),
        CoreError::UnknownProtocolVersion {
            version: PROTOCOL_VERSION + 1
        }
    );

    let mut bad_kind = buf;
    bad_kind[3] = 2;
    assert_eq!(
        Frame::decode(&bad_kind).unwrap_err(),
        CoreError::UnknownFrameKind { kind: 2 }
    );
}

#[test]
fn sample_value_reproduces_the_quantization_lattice() {
    for level in [-1000, -97, -3, 0, 1, 4, 250, 999] {
        let frame = Frame::sample(1, 0, 1, 1, level);
        let value = frame.sample_value(STEP).unwrap();
        let lattice = quantize(level as f64 * STEP, STEP).unwrap();
        assert_eq!(value.to_bits(), lattice.to_bits());
    }
    assert!(Frame::sample(1, 0, 1, 1, 0).sample_value(0.0).is_err());
    assert!(Frame::sample(1, 0, 1, 1, 0).sample_value(-STEP).is_err());
    assert!(Frame::sample(1, 0, 1, 1, 0)
        .sample_value(f64::NAN)
        .is_err());
}

#[test]
fn session_awaits_keyframe_before_accepting_samples() {
    let mut session = ReceiverSession::new(0x1234, 0);
    assert!(!session.is_synchronized());

    assert_eq!(
        session.accept(&Frame::sample(0x1234, 0, 7, 0, -3)),
        AcceptOutcome::AwaitingKeyframe
    );
    assert_eq!(session.stats().awaiting_keyframe, 1);
    assert!(!session.is_synchronized());

    assert_eq!(
        session.accept(&Frame::keyframe(0x1234, 0, 7, 0, -3)),
        AcceptOutcome::Accepted {
            keyframe: true,
            restart: false,
            gap: 0,
        }
    );
    assert!(session.is_synchronized());
    assert_eq!(session.stats().accepted, 1);
    assert_eq!(session.stats().keyframes, 1);
    assert_eq!(session.stats().restarts, 0);

    assert_eq!(
        session.accept(&Frame::sample(0x1234, 0, 7, 1, -3)),
        AcceptOutcome::Accepted {
            keyframe: false,
            restart: false,
            gap: 0,
        }
    );
}

#[test]
fn session_counts_duplicates_and_stale_frames() {
    let mut session = ReceiverSession::new(1, 0);
    session.accept(&Frame::keyframe(1, 0, 7, 10, 0));

    assert_eq!(session.accept(&Frame::sample(1, 0, 7, 10, 0)), AcceptOutcome::Duplicate);
    assert_eq!(
        session.accept(&Frame::sample(1, 0, 7, 8, 0)),
        AcceptOutcome::Stale { behind_by: 2 }
    );
    // A frame from before the session in a different epoch is simply
    // another epoch without a keyframe.
    assert_eq!(
        session.accept(&Frame::sample(1, 0, 6, 8, 0)),
        AcceptOutcome::AwaitingKeyframe
    );

    let stats = session.stats();
    assert_eq!(stats.duplicates, 1);
    assert_eq!(stats.stale, 1);
    assert_eq!(stats.accepted, 1); // only the initial keyframe
}

#[test]
fn session_counts_sequence_gaps_as_unarrived_rounds() {
    let mut session = ReceiverSession::new(1, 0);
    session.accept(&Frame::keyframe(1, 0, 7, 0, 0));

    // Sequence jumps 0 -> 3: rounds 1 and 2 produced no received frame.
    // On the live link the sender transmits only when its reporting
    // policy tells it to, so such gaps mix suppression with loss.
    assert_eq!(
        session.accept(&Frame::sample(1, 0, 7, 3, 5)),
        AcceptOutcome::Accepted {
            keyframe: false,
            restart: false,
            gap: 2,
        }
    );
    assert_eq!(session.stats().lost, 2);

    // Consecutive frames add nothing.
    session.accept(&Frame::sample(1, 0, 7, 4, 5));
    assert_eq!(session.stats().lost, 2);
}

#[test]
fn session_resyncs_on_a_keyframe_from_a_new_epoch() {
    let mut session = ReceiverSession::new(1, 0);
    session.accept(&Frame::keyframe(1, 0, 7, 4, 0));
    session.accept(&Frame::sample(1, 0, 7, 5, 0));

    // A sample from a restarted sender cannot resynchronize.
    assert_eq!(
        session.accept(&Frame::sample(1, 0, 8, 0, 1)),
        AcceptOutcome::AwaitingKeyframe
    );
    assert!(session.is_synchronized()); // old session still anchored

    // The keyframe does.
    assert_eq!(
        session.accept(&Frame::keyframe(1, 0, 8, 0, 1)),
        AcceptOutcome::Accepted {
            keyframe: true,
            restart: true,
            gap: 0,
        }
    );
    assert!(session.is_synchronized());
    let stats = session.stats();
    assert_eq!(stats.restarts, 1);
    assert_eq!(stats.awaiting_keyframe, 1);

    // The new epoch's sequence numbering starts over.
    assert_eq!(
        session.accept(&Frame::sample(1, 0, 8, 1, 1)),
        AcceptOutcome::Accepted {
            keyframe: false,
            restart: false,
            gap: 0,
        }
    );
}

#[test]
fn session_treats_a_mid_epoch_keyframe_as_a_heartbeat() {
    let mut session = ReceiverSession::new(1, 0);
    session.accept(&Frame::keyframe(1, 0, 7, 0, 0));

    assert_eq!(
        session.accept(&Frame::keyframe(1, 0, 7, 2, 1)),
        AcceptOutcome::Accepted {
            keyframe: true,
            restart: false,
            gap: 1,
        }
    );
    let stats = session.stats();
    assert_eq!(stats.keyframes, 2);
    assert_eq!(stats.restarts, 0);
    assert_eq!(stats.lost, 1);
}

#[test]
fn session_orders_sequence_numbers_across_wraparound() {
    let mut session = ReceiverSession::new(1, 0);
    session.accept(&Frame::keyframe(1, 0, 7, u32::MAX, 0));

    // 1 is two ahead of u32::MAX in wrapping arithmetic.
    assert_eq!(
        session.accept(&Frame::sample(1, 0, 7, 1, 0)),
        AcceptOutcome::Accepted {
            keyframe: false,
            restart: false,
            gap: 1,
        }
    );

    // A number far behind in wrapping terms is stale, not an advance.
    assert_eq!(
        session.accept(&Frame::sample(1, 0, 7, u32::MAX, 0)),
        AcceptOutcome::Stale { behind_by: 2 }
    );
}

#[test]
fn session_rejects_foreign_peers_before_any_state_change() {
    let mut session = ReceiverSession::new(0x1234, 0);

    // Wrong sender.
    assert_eq!(
        session.accept(&Frame::keyframe(0x4321, 0, 9, 0, 0)),
        AcceptOutcome::ForeignPeer {
            sender: 0x4321,
            channel: 0,
        }
    );
    assert!(!session.is_synchronized());

    // Right sender, wrong channel: a different stream entirely.
    assert_eq!(
        session.accept(&Frame::keyframe(0x1234, 1, 9, 0, 0)),
        AcceptOutcome::ForeignPeer {
            sender: 0x1234,
            channel: 1,
        }
    );
    assert!(!session.is_synchronized());

    let stats = session.stats();
    assert_eq!(stats.frames, 2);
    assert_eq!(stats.foreign, 2);
    assert_eq!(stats.accepted, 0);
}

#[test]
fn session_statistics_partition_every_presented_frame() {
    let mut session = ReceiverSession::new(1, 0);
    session.accept(&Frame::sample(1, 0, 7, 0, 0)); // awaiting keyframe
    session.accept(&Frame::keyframe(1, 0, 7, 0, 0)); // accepted
    session.accept(&Frame::sample(1, 0, 7, 2, 0)); // accepted with gap 1
    session.accept(&Frame::sample(1, 0, 7, 2, 0)); // duplicate
    session.accept(&Frame::sample(1, 0, 7, 1, 0)); // stale
    session.accept(&Frame::keyframe(2, 0, 7, 0, 0)); // foreign
    session.accept(&Frame::keyframe(1, 0, 9, 0, 0)); // restart

    let stats = session.stats();
    assert_eq!(stats.frames, 7);
    assert_eq!(
        stats.frames,
        stats.accepted + stats.duplicates + stats.stale + stats.awaiting_keyframe + stats.foreign
    );
    assert_eq!(stats.accepted, 3);
    assert_eq!(stats.keyframes, 2);
    assert_eq!(stats.restarts, 1);
    assert_eq!(stats.duplicates, 1);
    assert_eq!(stats.stale, 1);
    assert_eq!(stats.awaiting_keyframe, 1);
    assert_eq!(stats.foreign, 1);
    assert_eq!(stats.lost, 1);
}

#[test]
fn mesh_tracks_configured_streams_independently() {
    let mut mesh = ReceiverMesh::new(&[(1, 0), (2, 0)]);

    // Sender 1 opens a session and runs ahead to sequence 5.
    mesh.accept(&Frame::keyframe(1, 0, 7, 0, 0));
    for seq in 1..=5 {
        mesh.accept(&Frame::sample(1, 0, 7, seq, 0));
    }

    // Sender 2 joins late with its own epoch and numbering.
    assert!(matches!(
        mesh.accept(&Frame::keyframe(2, 0, 100, 0, 3)),
        MeshOutcome::Peer {
            sender: 2,
            channel: 0,
            outcome: AcceptOutcome::Accepted {
                keyframe: true,
                restart: false,
                gap: 0,
            },
        }
    ));

    // Sender 1 restarts: sender 2's session is untouched.
    mesh.accept(&Frame::keyframe(1, 0, 8, 0, 0));
    assert_eq!(mesh.session(1, 0).unwrap().stats().restarts, 1);
    assert_eq!(mesh.session(2, 0).unwrap().stats().restarts, 0);

    mesh.accept(&Frame::sample(2, 0, 100, 1, 3));
    assert_eq!(mesh.session(2, 0).unwrap().stats().accepted, 2);
    assert!(mesh.session(1, 0).unwrap().is_synchronized());
    assert!(mesh.session(2, 0).unwrap().is_synchronized());
}

#[test]
fn mesh_tracks_channels_of_one_sender_independently() {
    let mut mesh = ReceiverMesh::new(&[(1, 0), (1, 1)]);

    // Channel 0 opens a session and runs ahead; channel 1 stays silent.
    mesh.accept(&Frame::keyframe(1, 0, 7, 0, 0));
    mesh.accept(&Frame::sample(1, 0, 7, 3, 0));

    // Channel 1 opens late with its own epoch and sequence numbering.
    assert_eq!(
        mesh.accept(&Frame::keyframe(1, 1, 7, 0, 2)),
        MeshOutcome::Peer {
            sender: 1,
            channel: 1,
            outcome: AcceptOutcome::Accepted {
                keyframe: true,
                restart: false,
                gap: 0,
            },
        }
    );

    // Each stream keeps its own sequence space: channel 0 continues at 4,
    // channel 1 at 1.
    mesh.accept(&Frame::sample(1, 0, 7, 4, 0));
    mesh.accept(&Frame::sample(1, 1, 7, 1, 2));
    assert_eq!(mesh.session(1, 0).unwrap().stats().accepted, 3);
    assert_eq!(mesh.session(1, 1).unwrap().stats().accepted, 2);
    assert_eq!(mesh.sessions().count(), 2);
}

#[test]
fn mesh_counts_unknown_peers_without_tracking() {
    let mut mesh = ReceiverMesh::new(&[(1, 0)]);
    mesh.accept(&Frame::keyframe(1, 0, 7, 0, 0));
    for _ in 0..3 {
        mesh.accept(&Frame::sample(9, 0, 7, 1, 0));
    }

    assert_eq!(mesh.unknown_peers(), 3);
    assert!(mesh.session(9, 0).is_none());
    // Only the configured peer's own frames reached its session.
    let own = mesh.session(1, 0).unwrap().stats();
    assert_eq!(own.frames, 1);
    // Every presented frame is accounted for exactly once.
    assert_eq!(own.frames + mesh.unknown_peers(), 4);
}

#[test]
fn mesh_per_peer_statistics_stay_separate() {
    let mut mesh = ReceiverMesh::new(&[(1, 0), (2, 0)]);
    mesh.accept(&Frame::keyframe(1, 0, 7, 0, 0));
    mesh.accept(&Frame::keyframe(2, 0, 7, 0, 0));
    mesh.accept(&Frame::sample(1, 0, 7, 1, 0));
    mesh.accept(&Frame::sample(1, 0, 7, 2, 0)); // gap 0
    mesh.accept(&Frame::sample(2, 0, 7, 5, 0)); // gap 4

    let first = mesh.session(1, 0).unwrap().stats();
    let second = mesh.session(2, 0).unwrap().stats();
    assert_eq!(first.accepted, 3); // keyframe, seq 1, seq 2
    assert_eq!(first.lost, 0);
    assert_eq!(second.accepted, 2); // keyframe, seq 5
    assert_eq!(second.lost, 4);
    assert_eq!(mesh.sessions().count(), 2);
}
