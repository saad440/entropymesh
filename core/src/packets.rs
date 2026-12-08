//! Wire frames for the node-to-node observation exchange and their
//! receiver-side acceptance rules.
//!
//! A [`Frame`] is the transport-independent payload both firmware nodes
//! exchange over the radio link. The codec is fixed-length, allocation-free
//! and `no_std`, so the identical bytes go into any datagram transport.
//! The device layer only decides how the payload reaches the air.
//!
//! Each frame carries the protocol version, a frame kind, the sender node
//! id, a channel, a session epoch, a per-epoch sequence number and one
//! quantization level index. The channel selects the measurement quantity
//! within the sender (0 for temperature, 1 for humidity, ...): a stream
//! is one sender-channel pair, each stream has its own sequence numbering
//! and session, and the sequence number doubles as that stream's index,
//! which ties every radio frame to the same logical measurement round the
//! serial trace uses. The quantization step itself is not on the wire:
//! sender and receiver share it as a firmware constant, and the protocol
//! version changes whenever a wire-affecting constant changes. The
//! version byte and the frame-kind enum leave headroom for later
//! profiles - additional kinds or an authenticated variant - without
//! disturbing the telemetry conversation.
//!
//! Session semantics are deliberately strict:
//!
//! - A session begins only with a [`FrameKind::Keyframe`]. An ordinary
//!   [`FrameKind::Sample`] from an unknown or changed epoch cannot
//!   resynchronize a receiver, because the sender's predictive twin carries
//!   history the receiver does not share. Such a sample is counted as
//!   [`AcceptOutcome::AwaitingKeyframe`] and the reconstruction stays
//!   invalid until the next keyframe.
//! - Epochs only have to be distinct per boot, not ordered. The receiver
//!   treats any epoch change followed by a keyframe as a restart and
//!   resynchronizes.
//! - Within one epoch the receiver accepts strictly advancing sequence
//!   numbers, counts skipped numbers as rounds without a received frame,
//!   and rejects repeats ([`AcceptOutcome::Duplicate`]) and older frames
//!   ([`AcceptOutcome::Stale`]). On the live link those rounds mix policy
//!   suppression with radio loss - the sender transmits only on policy
//!   decisions, so a gap does not by itself prove loss. The sender's own
//!   transmission log is what separates the two. Ordering uses wrapping
//!   half-space arithmetic, so at most `2^31` frames may be outstanding;
//!   at a 1 Hz round rate the sequence number wraps only after roughly
//!   136 years.
//!
//! Three boundaries of responsibility which might be easy to miss:
//!
//! - **Time is not a packet rule.** The state machine sees frame content
//!   only, never a clock. A sender that goes silent leaves
//!   `is_synchronized` true and the last reconstruction standing
//!   indefinitely; recognizing "no frame for N seconds" as a problem is
//!   the firmware's job, where wall time exists.
//! - **Late arrival is assumed away.** On a direct link a frame arrives
//!   within milliseconds or is dropped. If that assumption ever broke,
//!   one case would be harmful: a stale keyframe from an old epoch
//!   arriving after a resynchronization looks exactly like a genuine
//!   restart (different epoch, keyframe present), and no header field
//!   distinguishes them. A limitation rather than handled;
//!   keyed or time-based epochs would close it.
//! - **Malformed frames stop at the decode call.** Whatever
//!   [`Frame::decode`] rejects never reaches [`ReceiverSession`], so the
//!   session statistics have no malformed counter and their per-frame
//!   partition stays exact; callers count decode failures themselves.

use alloc::collections::BTreeMap;

use crate::{observations::checked_step, CoreError};

/// Wire protocol version implemented by this module.
pub const PROTOCOL_VERSION: u8 = 1;

/// Magic bytes starting every frame (`"EM"`).
pub const FRAME_MAGIC: [u8; 2] = [0x45, 0x4D];

/// Encoded frame length in bytes.
pub const FRAME_LEN: usize = 19;

/// The two frame kinds and their wire encoding.
///
/// A keyframe always carries a self-contained quantization level and opens
/// or re-opens a session. A sample is a reading that the sender's
/// reporting policy selected for transmission within an established
/// session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameKind {
    /// Full observation that opens or resynchronizes a session.
    Keyframe,
    /// A reading sent because the sender's reporting policy selected this
    /// round for transmission; carries nothing a receiver can
    /// resynchronize from.
    Sample,
}

impl FrameKind {
    const KEYFRAME_BYTE: u8 = 0;
    const SAMPLE_BYTE: u8 = 1;

    const fn from_byte(byte: u8) -> Option<Self> {
        match byte {
            Self::KEYFRAME_BYTE => Some(Self::Keyframe),
            Self::SAMPLE_BYTE => Some(Self::Sample),
            _ => None,
        }
    }

    const fn to_byte(self) -> u8 {
        match self {
            Self::Keyframe => Self::KEYFRAME_BYTE,
            Self::Sample => Self::SAMPLE_BYTE,
        }
    }
}

/// One transport-independent observation frame.
///
/// Field order and encoding are fixed; see [`Frame::encode`] for the
/// little-endian layout. All fields round-trip exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    /// Protocol version this frame was produced for.
    pub version: u8,
    /// Frame kind.
    pub kind: FrameKind,
    /// Measurement quantity within the sender (0 = temperature, 1 =
    /// humidity, ...). Streams, sequence numbers and sessions are per
    /// sender-channel pair.
    pub channel: u8,
    /// Sender node id; on the device this is typically also the radio
    /// short address.
    pub sender: u16,
    /// Session epoch, distinct per boot: a per-run tag that receivers
    /// compare only for equality, never for order.
    pub epoch: u32,
    /// Sequence number within the epoch, doubling as the sender's stream
    /// index.
    pub seq: u32,
    /// Quantization level index of the observation.
    pub level: i32,
}

impl Frame {
    /// Builds a keyframe stamped with the current [`PROTOCOL_VERSION`].
    ///
    /// # Examples
    ///
    /// ```
    /// use entropymesh_core::packets::{Frame, FrameKind, PROTOCOL_VERSION};
    ///
    /// let frame = Frame::keyframe(0x1234, 0, 7, 0, -3);
    /// assert_eq!(frame.version, PROTOCOL_VERSION);
    /// assert_eq!(frame.kind, FrameKind::Keyframe);
    /// assert_eq!(frame.channel, 0);
    /// ```
    pub fn keyframe(sender: u16, channel: u8, epoch: u32, seq: u32, level: i32) -> Self {
        Self {
            version: PROTOCOL_VERSION,
            kind: FrameKind::Keyframe,
            sender,
            channel,
            epoch,
            seq,
            level,
        }
    }

    /// Builds an ordinary sample frame stamped with the current
    /// [`PROTOCOL_VERSION`].
    ///
    /// # Examples
    ///
    /// ```
    /// use entropymesh_core::packets::{Frame, FrameKind};
    ///
    /// let frame = Frame::sample(0x1234, 0, 7, 1, 12);
    /// assert_eq!(frame.kind, FrameKind::Sample);
    /// assert_eq!(frame.seq, 1);
    /// ```
    pub fn sample(sender: u16, channel: u8, epoch: u32, seq: u32, level: i32) -> Self {
        Self {
            version: PROTOCOL_VERSION,
            kind: FrameKind::Sample,
            sender,
            channel,
            epoch,
            seq,
            level,
        }
    }

    /// Encodes the frame into `buf`, which must hold exactly
    /// [`FRAME_LEN`] bytes.
    ///
    /// Layout (little-endian throughout): two magic bytes, protocol
    /// version, kind byte, channel byte, sender id, epoch, sequence
    /// number, quantization level index.
    ///
    /// # Examples
    ///
    /// ```
    /// use entropymesh_core::packets::{Frame, FRAME_LEN, FRAME_MAGIC};
    ///
    /// let mut buf = [0u8; FRAME_LEN];
    /// Frame::sample(0x1234, 0, 7, 1, 12).encode(&mut buf).unwrap();
    /// assert_eq!(&buf[0..2], &FRAME_MAGIC);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidFrameLength`] if `buf` cannot hold the
    /// frame; the buffer is left untouched in that case.
    pub fn encode(&self, buf: &mut [u8]) -> Result<(), CoreError> {
        if buf.len() < FRAME_LEN {
            return Err(CoreError::InvalidFrameLength {
                expected: FRAME_LEN,
                actual: buf.len(),
            });
        }
        buf[0..2].copy_from_slice(&FRAME_MAGIC);
        buf[2] = self.version;
        buf[3] = self.kind.to_byte();
        buf[4] = self.channel;
        buf[5..7].copy_from_slice(&self.sender.to_le_bytes());
        buf[7..11].copy_from_slice(&self.epoch.to_le_bytes());
        buf[11..15].copy_from_slice(&self.seq.to_le_bytes());
        buf[15..19].copy_from_slice(&self.level.to_le_bytes());
        Ok(())
    }

    /// Decodes a frame from `buf`, which must hold exactly [`FRAME_LEN`]
    /// bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use entropymesh_core::packets::{Frame, FrameKind, FRAME_LEN};
    ///
    /// let mut buf = [0u8; FRAME_LEN];
    /// Frame::keyframe(0x1234, 0, 7, 0, -3).encode(&mut buf).unwrap();
    /// let frame = Frame::decode(&buf).unwrap();
    /// assert_eq!(frame.kind, FrameKind::Keyframe);
    /// assert_eq!(frame.sender, 0x1234);
    /// assert_eq!(frame.epoch, 7);
    /// assert_eq!(frame.level, -3);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidFrameLength`] for a buffer of any other
    /// length, [`CoreError::UnknownFrameMagic`] if the magic bytes do not
    /// match, [`CoreError::UnknownProtocolVersion`] for a version this
    /// module does not implement, and [`CoreError::UnknownFrameKind`] for
    /// an unknown kind byte.
    pub fn decode(buf: &[u8]) -> Result<Self, CoreError> {
        if buf.len() != FRAME_LEN {
            return Err(CoreError::InvalidFrameLength {
                expected: FRAME_LEN,
                actual: buf.len(),
            });
        }
        let magic = [buf[0], buf[1]];
        if magic != FRAME_MAGIC {
            return Err(CoreError::UnknownFrameMagic { magic });
        }
        let version = buf[2];
        if version != PROTOCOL_VERSION {
            return Err(CoreError::UnknownProtocolVersion { version });
        }
        let kind = FrameKind::from_byte(buf[3])
            .ok_or(CoreError::UnknownFrameKind { kind: buf[3] })?;
        Ok(Self {
            version,
            kind,
            channel: buf[4],
            sender: u16::from_le_bytes([buf[5], buf[6]]),
            epoch: u32::from_le_bytes([buf[7], buf[8], buf[9], buf[10]]),
            seq: u32::from_le_bytes([buf[11], buf[12], buf[13], buf[14]]),
            level: i32::from_le_bytes([buf[15], buf[16], buf[17], buf[18]]),
        })
    }

    /// The observation on its quantization lattice, converting the level
    /// index with the shared quantization step.
    ///
    /// The sender stores `quantize(sample, step)`, which is exactly
    /// `level * step`. This conversion reproduces that value.
    ///
    /// # Examples
    ///
    /// ```
    /// use entropymesh_core::packets::Frame;
    /// use entropymesh_core::observations::quantize;
    ///
    /// let frame = Frame::sample(0x1234, 0, 7, 1, -3);
    /// // The lattice point itself, reproduced bit-for-bit:
    /// assert_eq!(
    ///     frame.sample_value(0.05).unwrap(),
    ///     quantize(frame.level as f64 * 0.05, 0.05).unwrap()
    /// );
    /// assert_eq!(format!("{:.2}", frame.sample_value(0.05).unwrap()), "-0.15");
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidParameter`] if `step` is zero, negative
    /// or not finite, mirroring [`quantize`](crate::observations::quantize).
    pub fn sample_value(&self, step: f64) -> Result<f64, CoreError> {
        checked_step(step)?;
        Ok(self.level as f64 * step)
    }
}

/// What a [`ReceiverSession`] decided about one frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcceptOutcome {
    /// The frame advanced the session. `keyframe` reports the frame kind,
    /// `restart` reports an epoch change (the first accepted keyframe of a
    /// session counts as a restart only if a previous epoch existed), and
    /// `gap` reports how many sequence numbers never arrived - rounds
    /// suppressed by policy and frames lost on air are mixed together
    /// there, since a datagram receiver cannot tell them apart.
    Accepted {
        /// The frame was a keyframe.
        keyframe: bool,
        /// The frame switched to a new epoch.
        restart: bool,
        /// Sequence numbers skipped before this frame.
        gap: u32,
    },
    /// Same sequence number as the last accepted frame.
    Duplicate,
    /// Sequence number behind the last accepted frame; the field reports
    /// the distance.
    Stale {
        /// How far behind the last accepted frame.
        behind_by: u32,
    },
    /// A sample frame outside any established session; ignored until the
    /// next keyframe.
    AwaitingKeyframe,
    /// The frame came from a stream other than the configured
    /// sender-channel pair.
    ForeignPeer {
        /// The rejected sender id.
        sender: u16,
        /// The rejected channel.
        channel: u8,
    },
}

/// Cumulative acceptance statistics of a [`ReceiverSession`].
///
/// Every frame passed to [`ReceiverSession::accept`] is counted exactly
/// once: `frames` equals the sum of `accepted`, `duplicates`, `stale`,
/// `awaiting_keyframe` and `foreign`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SessionStats {
    /// Frames presented to the session.
    pub frames: u64,
    /// Frames accepted into the session.
    pub accepted: u64,
    /// Accepted keyframes.
    pub keyframes: u64,
    /// Epoch changes resynchronized by a keyframe.
    pub restarts: u64,
    /// Rejected repeat frames.
    pub duplicates: u64,
    /// Rejected behind-the-session frames.
    pub stale: u64,
    /// Rejected sample frames outside an established session.
    pub awaiting_keyframe: u64,
    /// Rejected frames from other streams (sender or channel mismatch).
    pub foreign: u64,
    /// Sequence numbers that never arrived: policy suppression and radio
    /// loss combined, which a datagram receiver cannot separate.
    pub lost: u64,
}

/// Receiver-side session state for one configured stream: a sender id
/// and one of its channels.
///
/// The session tracks ordering, loss and restart evidence for the frames
/// it is shown; the reconstructed value itself (hold or predictive twin)
/// is applied by the receiver firmware following the reporting semantics.
/// The session deliberately does not reason about wall-clock staleness.
/// Each channel is its own stream with its own session; a receiver
/// listening to several streams holds one session per sender-channel
/// pair, which is what [`ReceiverMesh`] provides.
///
/// # Examples
///
/// ```
/// use entropymesh_core::packets::{AcceptOutcome, Frame, ReceiverSession};
///
/// let mut session = ReceiverSession::new(0x1234, 0);
///
/// // A sample cannot start a session; reconstruction stays invalid.
/// assert_eq!(
///     session.accept(&Frame::sample(0x1234, 0, 7, 0, -3)),
///     AcceptOutcome::AwaitingKeyframe
/// );
/// assert!(!session.is_synchronized());
///
/// // The keyframe opens the session.
/// assert_eq!(
///     session.accept(&Frame::keyframe(0x1234, 0, 7, 0, -3)),
///     AcceptOutcome::Accepted { keyframe: true, restart: false, gap: 0 }
/// );
/// assert!(session.is_synchronized());
///
/// // Sequence advance of three with one packet missing in between.
/// assert_eq!(
///     session.accept(&Frame::sample(0x1234, 0, 7, 3, 5)),
///     AcceptOutcome::Accepted { keyframe: false, restart: false, gap: 2 }
/// );
/// ```
#[derive(Debug, Clone)]
pub struct ReceiverSession {
    sender: u16,
    channel: u8,
    epoch: Option<u32>,
    last_seq: u32,
    synchronized: bool,
    stats: SessionStats,
}

impl ReceiverSession {
    /// Creates a session listening to one stream: `sender` on `channel`
    /// and nothing else.
    ///
    /// # Examples
    ///
    /// ```
    /// use entropymesh_core::packets::ReceiverSession;
    ///
    /// let session = ReceiverSession::new(0x1234, 0);
    /// assert_eq!(session.sender(), 0x1234);
    /// assert_eq!(session.channel(), 0);
    /// assert!(!session.is_synchronized());
    /// assert_eq!(session.stats().frames, 0);
    /// ```
    pub fn new(sender: u16, channel: u8) -> Self {
        Self {
            sender,
            channel,
            epoch: None,
            last_seq: 0,
            synchronized: false,
            stats: SessionStats::default(),
        }
    }

    /// The configured sender id.
    pub fn sender(&self) -> u16 {
        self.sender
    }

    /// The configured channel.
    pub fn channel(&self) -> u8 {
        self.channel
    }

    /// Whether a keyframe has established the session, i.e. whether the
    /// reconstruction on this receiver is currently anchored to a known
    /// sender state. The flag stays true while frames go missing; judging
    /// silence is the caller's task.
    pub fn is_synchronized(&self) -> bool {
        self.synchronized
    }

    /// The cumulative acceptance statistics.
    pub fn stats(&self) -> &SessionStats {
        &self.stats
    }

    /// Applies the acceptance rules to `frame` and updates the statistics.
    ///
    /// The rules are, in order: frames from other streams (sender or
    /// channel mismatch) are rejected; a frame from the established epoch
    /// is ordered by wrapping sequence arithmetic (repeat, behind or
    /// advancing with a gap); a frame from any other epoch is accepted
    /// only as a keyframe, which resynchronizes the session.
    pub fn accept(&mut self, frame: &Frame) -> AcceptOutcome {
        self.stats.frames += 1;
        if frame.sender != self.sender || frame.channel != self.channel {
            self.stats.foreign += 1;
            return AcceptOutcome::ForeignPeer {
                sender: frame.sender,
                channel: frame.channel,
            };
        }
        if self.epoch == Some(frame.epoch) {
            let ahead = frame.seq.wrapping_sub(self.last_seq);
            if ahead == 0 {
                self.stats.duplicates += 1;
                return AcceptOutcome::Duplicate;
            }
            if ahead >= 0x8000_0000 {
                self.stats.stale += 1;
                return AcceptOutcome::Stale {
                    behind_by: self.last_seq.wrapping_sub(frame.seq),
                };
            }
            let gap = ahead - 1;
            self.stats.lost += gap as u64;
            self.last_seq = frame.seq;
            self.stats.accepted += 1;
            let keyframe = frame.kind == FrameKind::Keyframe;
            if keyframe {
                self.stats.keyframes += 1;
            }
            AcceptOutcome::Accepted {
                keyframe,
                restart: false,
                gap,
            }
        } else {
            // A different epoch: only a keyframe may (re)open the session.
            if frame.kind != FrameKind::Keyframe {
                self.stats.awaiting_keyframe += 1;
                return AcceptOutcome::AwaitingKeyframe;
            }
            let restart = self.epoch.is_some();
            if restart {
                self.stats.restarts += 1;
            }
            self.epoch = Some(frame.epoch);
            self.last_seq = frame.seq;
            self.synchronized = true;
            self.stats.accepted += 1;
            self.stats.keyframes += 1;
            AcceptOutcome::Accepted {
                keyframe: true,
                restart,
                gap: 0,
            }
        }
    }
}

/// What a [`ReceiverMesh`] decided about one frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshOutcome {
    /// The frame matched a configured stream and was handed to that
    /// stream's [`ReceiverSession`].
    Peer {
        /// The sender id the frame was dispatched to.
        sender: u16,
        /// The channel the frame was dispatched to.
        channel: u8,
        /// The session's acceptance decision.
        outcome: AcceptOutcome,
    },
    /// The frame came from a stream outside the configured peer set;
    /// counted, never tracked.
    UnknownPeer {
        /// The sender id that has no session.
        sender: u16,
        /// The channel that has no session.
        channel: u8,
    },
}

/// Receiver-side sessions for a fixed set of known streams.
///
/// A [`ReceiverMesh`] holds one [`ReceiverSession`] per configured
/// sender-channel pair and dispatches frames by that pair, so one
/// receiver tracks any number of independent streams without the
/// sessions interfering: a restart of one sender leaves every other
/// session untouched, and the channels of one sender are separate
/// streams too. Frames from streams outside the configured set are
/// counted, never tracked. The peer set is fixed at construction; the
/// bench design uses configured peers, and the set is bounded by that
/// configuration.
///
/// # Examples
///
/// ```
/// use entropymesh_core::packets::{AcceptOutcome, Frame, MeshOutcome, ReceiverMesh};
///
/// let mut mesh = ReceiverMesh::new(&[(0x0001, 0), (0x0002, 0)]);
///
/// // Node 1 joins with a keyframe; node 2 has not spoken yet.
/// let frame = Frame::keyframe(0x0001, 0, 7, 0, -3);
/// assert!(matches!(
///     mesh.accept(&frame),
///     MeshOutcome::Peer {
///         outcome: AcceptOutcome::Accepted { keyframe: true, .. },
///         ..
///     }
/// ));
/// assert!(mesh.session(0x0001, 0).unwrap().is_synchronized());
/// assert!(!mesh.session(0x0002, 0).unwrap().is_synchronized());
///
/// // Stream (0x0009, 0) was never configured: counted, not tracked.
/// assert_eq!(
///     mesh.accept(&Frame::sample(0x0009, 0, 7, 0, 1)),
///     MeshOutcome::UnknownPeer {
///         sender: 0x0009,
///         channel: 0,
///     }
/// );
/// assert_eq!(mesh.unknown_peers(), 1);
/// assert!(mesh.session(0x0009, 0).is_none());
/// ```
#[derive(Debug, Clone)]
pub struct ReceiverMesh {
    sessions: BTreeMap<(u16, u8), ReceiverSession>,
    unknown: u64,
}

impl ReceiverMesh {
    /// Creates one fresh session per unique sender-channel pair in
    /// `peers`.
    ///
    /// # Examples
    ///
    /// ```
    /// use entropymesh_core::packets::ReceiverMesh;
    ///
    /// let mesh = ReceiverMesh::new(&[(5, 0), (5, 1), (6, 0)]);
    /// assert_eq!(mesh.sessions().count(), 3);
    /// assert!(!mesh.session(5, 0).unwrap().is_synchronized());
    /// assert_eq!(mesh.unknown_peers(), 0);
    /// ```
    pub fn new(peers: &[(u16, u8)]) -> Self {
        let sessions = peers
            .iter()
            .copied()
            .map(|(sender, channel)| {
                ((sender, channel), ReceiverSession::new(sender, channel))
            })
            .collect();
        Self {
            sessions,
            unknown: 0,
        }
    }

    /// Dispatches `frame` to the session of its sender-channel pair, or
    /// counts it as unknown.
    pub fn accept(&mut self, frame: &Frame) -> MeshOutcome {
        let peer = (frame.sender, frame.channel);
        match self.sessions.get_mut(&peer) {
            Some(session) => MeshOutcome::Peer {
                sender: frame.sender,
                channel: frame.channel,
                outcome: session.accept(frame),
            },
            None => {
                self.unknown += 1;
                MeshOutcome::UnknownPeer {
                    sender: frame.sender,
                    channel: frame.channel,
                }
            }
        }
    }

    /// The session of one configured sender-channel pair, if it exists.
    pub fn session(&self, sender: u16, channel: u8) -> Option<&ReceiverSession> {
        self.sessions.get(&(sender, channel))
    }

    /// All configured sessions, in peer order.
    pub fn sessions(&self) -> impl Iterator<Item = &ReceiverSession> + '_ {
        self.sessions.values()
    }

    /// Frames from streams outside the configured set so far.
    pub fn unknown_peers(&self) -> u64 {
        self.unknown
    }
}
