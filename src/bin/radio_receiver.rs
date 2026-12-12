#![no_std]
#![no_main]
#![deny(
    clippy::mem_forget,
    reason = "mem::forget is generally not safe to do with esp_hal types, especially those \
    holding buffers for the duration of a data transfer."
)]
#![deny(clippy::large_stack_frames)]

use esp_println::println;

use esp_hal::clock::CpuClock;
use esp_hal::delay::Delay;
use esp_hal::main;
use esp_hal::time::{Duration, Instant};

use entropymesh::radio::{
    node_id_or, peer_id_or, Ieee802154Radio, RadioRx, CHANNEL_TEMPERATURE, PAN_ID, RADIO_CHANNEL,
};
use entropymesh::telemetry::{
    PREDICT_LEARNING_RATE, PREDICT_ORDER, PREDICT_TOLERANCE_DEGC, QUANT_STEP_DEGC,
};
use entropymesh_core::packets::{AcceptOutcome, Frame, FrameKind};
use entropymesh_core::receiver::ReceiverFeed;
use entropymesh_core::reporting::ReportPolicy;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

// This creates a default app-descriptor required by the esp-idf bootloader.
// For more information see: <https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/system/app_image_format.html#application-description>
esp_bootloader_esp_idf::esp_app_desc!();

/// How often the receive loop polls the radio. The sender emits at most a
/// frame per measurement round, far below what the driver's receive queue
/// holds between polls.
const POLL_PERIOD_MS: u32 = 10;

/// Period of the cumulative status row, aligned with the sender's
/// measurement period so both captures advance at the same wall rate.
const STATUS_PERIOD_MS: u64 = 1000;

/// Node id flashed into the image when the build-time `EM_NODE_ID`
/// variable is unset or zero.
const DEFAULT_NODE_ID: u16 = 2;

/// Sender id listened for when the build-time `EM_PEER_ID` variable is
/// unset or zero.
const DEFAULT_PEER_ID: u16 = 1;

#[allow(
    clippy::large_stack_frames,
    reason = "it's not unusual to allocate larger buffers etc. in main"
)]
#[main]
fn main() -> ! {
    // Global heap for the alloc-based entropymesh-core types and the radio
    // driver's frame buffers.
    esp_alloc::heap_allocator!(size: 32 * 1024);

    let config = esp_hal::Config::default().with_cpu_clock(CpuClock::max());
    let peripherals = esp_hal::init(config);
    let delay = Delay::new();

    let node_id = node_id_or(DEFAULT_NODE_ID);
    let peer_id = peer_id_or(DEFAULT_PEER_ID);
    let mut radio = Ieee802154Radio::new(peripherals.IEEE802154, node_id);

    println!("entropymesh radio receiver: node {node_id}, peer {peer_id}, PAN {PAN_ID:#04x}, radio channel {RADIO_CHANNEL}");
    println!("listening for temperature frames (channel {CHANNEL_TEMPERATURE}); predictive twin order {PREDICT_ORDER} mu {PREDICT_LEARNING_RATE}");

    // The receiver half of the same policy the sender runs: identical twin
    // parameters, so the twins are bit-identical while no frame is lost.
    let policy = ReportPolicy::Predictive {
        order: PREDICT_ORDER,
        learning_rate: PREDICT_LEARNING_RATE,
        tolerance: PREDICT_TOLERANCE_DEGC,
    };
    let mut feed = ReceiverFeed::new(policy).expect("constant twin parameters are valid");
    feed.bind_stream(peer_id, CHANNEL_TEMPERATURE);

    println!("# rx,<t_ms>,<seq>,<keyframe|sample>,<outcome>,rssi=<dBm>,lqi=<0-255>,recon=<degC>,pred=<degC>");
    println!("# rxstat,<t_ms>,sync=<0|1>,recon=<degC>,reconidx=<idx>,pred=<degC>,frames,acc,kf,rst,dup,stale,wait,foreign,lost,mal");
    println!("# rxdecode,<t_ms>,<error> and # rxmac,<t_ms>,<error> report frames that never reach the session");
    println!("# recon/pred are '-' when no frame has been accepted yet");

    let start = Instant::now();
    let mut next_status = start + Duration::from_millis(STATUS_PERIOD_MS);
    // Frames that failed below the session layer: MAC corruption or a
    // payload that did not decode. The session counters stay exact by
    // design (packets.rs), so these are counted here.
    let mut malformed: u64 = 0;

    loop {
        // Drain whatever the radio has queued.
        while let Some(result) = radio.poll() {
            let t_ms = (Instant::now() - start).as_millis();
            let packet = match result {
                Ok(packet) => packet,
                Err(e) => {
                    malformed += 1;
                    println!("# rxmac,{t_ms},{e:?}");
                    continue;
                }
            };
            let frame = match Frame::decode(&packet.payload) {
                Ok(frame) => frame,
                Err(e) => {
                    malformed += 1;
                    println!("# rxdecode,{t_ms},{e:?}");
                    continue;
                }
            };
            let seq = frame.seq;
            let kind = match frame.kind {
                FrameKind::Keyframe => "keyframe",
                FrameKind::Sample => "sample",
            };
            // A validated step cannot fail, and every rejected outcome
            // leaves the feed untouched.
            let outcome = feed
                .offer(&frame, QUANT_STEP_DEGC)
                .expect("the constant quantization step is valid");
            match outcome {
                AcceptOutcome::Accepted {
                    keyframe,
                    restart,
                    gap,
                } => {
                    let reconstruction = feed
                        .reconstruction()
                        .expect("an accepted frame sets the reconstruction");
                    let prediction = feed
                        .twin_prediction()
                        .expect("the predictive twin is always present");
                    println!(
                        "# rx,{t_ms},{seq},{kind},accepted,kf={keyframe},rst={restart},gap={gap},rssi={},lqi={},recon={:.6},pred={:.6}",
                        packet.rssi, packet.lqi, reconstruction.sample, prediction,
                    );
                }
                AcceptOutcome::Duplicate => println!(
                    "# rx,{t_ms},{seq},{kind},duplicate,rssi={},lqi={},recon=-,pred=-",
                    packet.rssi, packet.lqi,
                ),
                AcceptOutcome::Stale { behind_by } => println!(
                    "# rx,{t_ms},{seq},{kind},stale{behind_by},rssi={},lqi={},recon=-,pred=-",
                    packet.rssi, packet.lqi,
                ),
                AcceptOutcome::AwaitingKeyframe => println!(
                    "# rx,{t_ms},{seq},{kind},awaiting,rssi={},lqi={},recon=-,pred=-",
                    packet.rssi, packet.lqi,
                ),
                AcceptOutcome::ForeignPeer { sender, channel } => println!(
                    "# rx,{t_ms},{seq},{kind},foreign(sender={sender},channel={channel}),rssi={},lqi={},recon=-,pred=-",
                    packet.rssi, packet.lqi,
                ),
            }
        }

        if Instant::now() >= next_status {
            let t_ms = (Instant::now() - start).as_millis();
            let sync = u8::from(feed.session().is_synchronized());
            let prediction = feed
                .twin_prediction()
                .expect("the predictive twin is always present");
            let stats = feed.session().stats();
            match feed.reconstruction() {
                Some(reconstruction) => println!(
                    "# rxstat,{t_ms},sync={sync},recon={:.6},reconidx={},pred={:.6},frames={},acc={},kf={},rst={},dup={},stale={},wait={},foreign={},lost={},mal={malformed}",
                    reconstruction.sample,
                    reconstruction.index,
                    prediction,
                    stats.frames,
                    stats.accepted,
                    stats.keyframes,
                    stats.restarts,
                    stats.duplicates,
                    stats.stale,
                    stats.awaiting_keyframe,
                    stats.foreign,
                    stats.lost,
                ),
                None => println!(
                    "# rxstat,{t_ms},sync={sync},recon=-,reconidx=-,pred={:.6},frames={},acc={},kf={},rst={},dup={},stale={},wait={},foreign={},lost={},mal={malformed}",
                    prediction,
                    stats.frames,
                    stats.accepted,
                    stats.keyframes,
                    stats.restarts,
                    stats.duplicates,
                    stats.stale,
                    stats.awaiting_keyframe,
                    stats.foreign,
                    stats.lost,
                ),
            }
            next_status += Duration::from_millis(STATUS_PERIOD_MS);
        }

        delay.delay_millis(POLL_PERIOD_MS);
    }
}
