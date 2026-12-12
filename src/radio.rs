//! Radio transport for the node-to-node observation link.
//!
//! The wire payload itself is transport-agnostic - a
//! [`Frame`](entropymesh_core::packets::Frame) defined in
//! `entropymesh-core`. This module is the device-side seam the firmware is
//! written against: the sender emits frames through [`RadioTx`], the
//! receiver polls [`RadioRx`], and the concrete transport is selected at
//! compile time. Today's transport is IEEE 802.15.4 raw frames
//! ([`Ieee802154Radio`]); the seam keeps a second datagram transport (for
//! example ESP-NOW) addable without touching the sender or receiver logic.
//!
//! IEEE 802.15.4 has no association procedure: "pairing" two boards means
//! flashing the same static configuration - the PAN id and radio channel
//! (the constants below) plus one short address per board. The short
//! address is the build-time node id ([`node_id_or`], passed per board in
//! the `EM_NODE_ID` environment variable at flash time). Data frames are
//! addressed to the PAN broadcast address, so every board's hardware
//! filter accepts them. Protocol-level filtering happens above this seam,
//! on the frame's sender id and channel fields.
//!
//! Heartbeat keyframes (sent every [`HEARTBEAT_PERIOD`] rounds by the
//! sender) re-anchor the receiver's *session*: a late joiner or a receiver
//! desynchronized by an epoch change waits at most one heartbeat interval
//! for the next keyframe. They deliberately do not reset the predictive
//! twins on both sides: resetting would discard the learned filter and
//! force a burst of transmissions while a fresh predictor re-converges,
//! whereas the divergence that accumulates after a lost transmitted frame
//! stays bounded by the size of the missed change and only affects the
//! estimates of suppressed rounds (received reconstructions remain exact
//! throughout).

use alloc::vec::Vec;

use esp_hal::peripherals::IEEE802154;
use esp_radio::ieee802154::{Config, Frame as MacFrame, Ieee802154};
use ieee802154::mac::{
    Address, FrameContent, FrameType, FrameVersion, Header, PanId, ShortAddress,
};

use entropymesh_core::packets::{Frame, FRAME_LEN};

/// 16-bit PAN id shared by every board of an experiment.
pub const PAN_ID: u16 = 0x1AE5;

/// 2.4 GHz radio channel shared by every board (channel 15, 2.425 GHz).
pub const RADIO_CHANNEL: u8 = 15;

/// Quantity channel of the temperature stream inside a node.
pub const CHANNEL_TEMPERATURE: u8 = 0;

/// Heartbeat keyframe period in measurement rounds. Bounds how long a
/// late-joining or desynchronized receiver waits for a resynchronization
/// anchor.
pub const HEARTBEAT_PERIOD: u32 = 60;

/// PAN-broadcast short address: frames addressed here are accepted by
/// every board's hardware address filter.
pub const BROADCAST_SHORT_ADDRESS: u16 = 0xFFFF;

/// Errors the transport seam reports to the firmware.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadioError {
    /// The protocol frame did not encode into a transport buffer.
    Encode,
    /// The transport refused the transmission; with clear-channel
    /// assessment enabled this includes a busy channel. The frame is
    /// lost - there is no acknowledgment and no retransmission.
    TxFailed,
    /// A frame arrived corrupted below the payload layer and never
    /// surfaced as payload bytes.
    RxMalformed,
}

/// One received transport payload with its link metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadioPacket {
    /// Transport payload bytes, exactly one protocol frame long.
    pub payload: [u8; FRAME_LEN],
    /// Received signal strength indicator, in dBm.
    pub rssi: i8,
    /// Link quality indicator reported by the radio hardware.
    pub lqi: u8,
}

/// Send half of the transport seam.
pub trait RadioTx {
    /// Encodes and transmits one protocol frame. Delivery is best effort
    /// by contract; the only failure signals are local ones (encoding, or
    /// a transmission refused by clear-channel assessment).
    ///
    /// # Errors
    ///
    /// Returns [`RadioError::Encode`] or [`RadioError::TxFailed`].
    fn send(&mut self, frame: &Frame) -> Result<(), RadioError>;
}

/// Receive half of the transport seam.
pub trait RadioRx {
    /// Returns the next received protocol frame, if one is queued. Frames
    /// that are not data frames of the expected payload length are
    /// skipped, so every returned payload is a candidate for
    /// [`Frame::decode`](entropymesh_core::packets::Frame::decode).
    fn poll(&mut self) -> Option<Result<RadioPacket, RadioError>>;
}

/// Build-time node id, flashed per board through the `EM_NODE_ID`
/// environment variable (`build.rs` normalizes the unset case to `"0"`).
///
/// Returns `default` when the variable is unset or zero, so the radio
/// firmware binaries can carry their own role defaults.
#[must_use]
pub fn node_id_or(default: u16) -> u16 {
    match env!("EM_NODE_ID").parse::<u16>() {
        Ok(0) | Err(_) => default,
        Ok(id) => id,
    }
}

/// Build-time peer id for receiver images, flashed through the
/// `EM_PEER_ID` environment variable (`build.rs` normalizes the unset case
/// to `"0"`).
///
/// Returns `default` when the variable is unset or zero. A receiver binds
/// its reconstruction state to one sender id, so frames from other senders
/// are counted as foreign instead of being tracked.
#[must_use]
pub fn peer_id_or(default: u16) -> u16 {
    match env!("EM_PEER_ID").parse::<u16>() {
        Ok(0) | Err(_) => default,
        Ok(id) => id,
    }
}

/// IEEE 802.15.4 raw-frame backend of the transport seam.
///
/// Owns the esp-radio driver together with its radio-clock guards. On the
/// device it lives in `main`'s frame, which never returns.
pub struct Ieee802154Radio<'d> {
    driver: Ieee802154<'d>,
    node: u16,
    mac_seq: u8,
}

impl<'d> Ieee802154Radio<'d> {
    /// Creates the driver for `node_id` on the shared PAN and channel and
    /// starts receiving.
    pub fn new(radio: IEEE802154<'d>, node_id: u16) -> Self {
        let mut driver = Ieee802154::new(radio);
        driver.set_config(Config {
            pan_id: Some(PAN_ID),
            short_addr: Some(node_id),
            rx_when_idle: true,
            channel: RADIO_CHANNEL,
            ..Config::default()
        });
        driver.start_receive();
        Self {
            driver,
            node: node_id,
            mac_seq: 0,
        }
    }
}

impl RadioTx for Ieee802154Radio<'_> {
    fn send(&mut self, frame: &Frame) -> Result<(), RadioError> {
        let mut payload = [0u8; FRAME_LEN];
        frame.encode(&mut payload).map_err(|_| RadioError::Encode)?;

        let mac_frame = MacFrame {
            header: Header {
                frame_type: FrameType::Data,
                frame_pending: false,
                ack_request: false,
                pan_id_compress: false,
                seq_no_suppress: false,
                ie_present: false,
                version: FrameVersion::Ieee802154_2006,
                seq: self.mac_seq,
                destination: Some(Address::Short(
                    PanId(PAN_ID),
                    ShortAddress(BROADCAST_SHORT_ADDRESS),
                )),
                source: Some(Address::Short(PanId(PAN_ID), ShortAddress(self.node))),
                auxiliary_security_header: None,
            },
            content: FrameContent::Data,
            payload: Vec::from(payload.as_slice()),
            footer: [0; 2],
        };
        self.mac_seq = self.mac_seq.wrapping_add(1);

        // Clear-channel assessment: refuse to send while the channel is
        // busy, which is the link's loss mechanism under congestion.
        self.driver
            .transmit(&mac_frame, true)
            .map_err(|_| RadioError::TxFailed)
    }
}

impl RadioRx for Ieee802154Radio<'_> {
    fn poll(&mut self) -> Option<Result<RadioPacket, RadioError>> {
        loop {
            match self.driver.received() {
                None => return None,
                Some(Err(_)) => return Some(Err(RadioError::RxMalformed)),
                Some(Ok(received)) => {
                    if matches!(received.frame.content, FrameContent::Data)
                        && received.frame.payload.len() == FRAME_LEN
                    {
                        let mut payload = [0u8; FRAME_LEN];
                        payload.copy_from_slice(&received.frame.payload);
                        return Some(Ok(RadioPacket {
                            payload,
                            rssi: received.rssi,
                            lqi: received.lqi,
                        }));
                    }
                    // Beacon, acknowledgement or foreign-length frame on
                    // the PAN: not ours, keep polling.
                }
            }
        }
    }
}
