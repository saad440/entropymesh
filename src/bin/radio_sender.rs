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
use esp_hal::i2c::master::{Config, I2c};
use esp_hal::main;
use esp_hal::rng::Rng;
use esp_hal::time::{Duration, Instant};

use entropymesh::radio::{
    node_id_or, Ieee802154Radio, RadioTx, CHANNEL_TEMPERATURE, HEARTBEAT_PERIOD,
};
use entropymesh::sht40;
use entropymesh::telemetry::{
    Telemetry, DELTA_TOLERANCE_DEGC, PERIODIC_PERIOD, PREDICT_LEARNING_RATE, PREDICT_ORDER,
    PREDICT_TOLERANCE_DEGC, QUANT_STEP_DEGC,
};
use entropymesh_core::packets::Frame;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

// This creates a default app-descriptor required by the esp-idf bootloader.
// For more information see: <https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/system/app_image_format.html#application-description>
esp_bootloader_esp_idf::esp_app_desc!();

/// Sampling period of the serial observation trace.
const SAMPLE_PERIOD_MS: u64 = 1000;

/// Node id flashed into the image when the build-time `EM_NODE_ID`
/// variable is unset or zero.
const DEFAULT_NODE_ID: u16 = 1;

/// Waits until `deadline`, ignoring time already lost to overruns.
fn sleep_until(delay: &Delay, deadline: Instant) {
    let remaining = deadline - Instant::now();
    if remaining > Duration::from_micros(0) {
        delay.delay_micros(remaining.as_micros() as u32);
    }
}

/// Emits one observation frame and reports it as a trace comment row.
fn emit(radio: &mut Ieee802154Radio<'_>, frame: &Frame, t_ms: u64, round: u32, kind: &str) {
    match radio.send(frame) {
        Ok(()) => println!("# radio,tx,{t_ms},{round},{},{}", frame.seq, kind),
        Err(e) => println!("# radio,txfail,{t_ms},{round},{},{e:?}", frame.seq),
    }
}

#[allow(
    clippy::large_stack_frames,
    reason = "it's not unusual to allocate larger buffers etc. in main"
)]
#[main]
fn main() -> ! {
    // Global heap for the alloc-based entropymesh-core types and the radio
    // driver's frame buffers; 32 KiB as in the sensor-only firmware.
    esp_alloc::heap_allocator!(size: 32 * 1024);

    let config = esp_hal::Config::default().with_cpu_clock(CpuClock::max());
    let peripherals = esp_hal::init(config);
    let delay = Delay::new();

    let node_id = node_id_or(DEFAULT_NODE_ID);
    // Boot session tag: distinct per boot, unordered by design (receivers
    // compare epochs only for equality, so a restart is detected by the
    // change, not by direction).
    let epoch = Rng::new().random();
    let mut radio = Ieee802154Radio::new(peripherals.IEEE802154, node_id);

    println!("entropymesh radio sender: node {node_id}, epoch {epoch:#010x}, PAN {:#04x}, radio channel {}", 
        entropymesh::radio::PAN_ID, entropymesh::radio::RADIO_CHANNEL);
    println!("SHT40 on I2C0, SDA=GPIO6 SCL=GPIO7");

    let mut i2c = match I2c::new(peripherals.I2C0, Config::default()) {
        Ok(i2c) => i2c
            .with_sda(peripherals.GPIO6)
            .with_scl(peripherals.GPIO7),
        Err(e) => {
            println!("i2c init failed: {e:?}");
            loop {
                delay.delay_millis(1000);
            }
        }
    };

    let mut found = 0;
    for addr in 0x08..=0x77u8 {
        if i2c.write(addr, &[0x00]).is_ok() {
            println!("  device responding at 0x{addr:02X}");
            found += 1;
        }
    }
    if found == 0 {
        println!("  no devices responding; check VDD=3V3, GND, SDA/SCL wiring");
    }

    match sht40::read_serial_number(&mut i2c, &delay, sht40::DEFAULT_ADDRESS) {
        Ok(serial) => println!("sht40 serial number: 0x{serial:08X}"),
        Err(e) => println!("sht40 serial number read failed: {e:?}"),
    }

    let mut telemetry = Telemetry::new().expect("constant reporting parameters are valid");
    println!(
        "telemetry: quantization step {QUANT_STEP_DEGC} degC, periodic every {PERIODIC_PERIOD}, \
         delta tol {DELTA_TOLERANCE_DEGC} degC, predictive order {PREDICT_ORDER} \
         mu {PREDICT_LEARNING_RATE} tol {PREDICT_TOLERANCE_DEGC} degC, \
         heartbeat every {HEARTBEAT_PERIOD} rounds on channel {CHANNEL_TEMPERATURE}"
    );

    println!("# t_ms,round,temp_degc,rh_percent,temp_q,pred,err,tx_p,tx_d,tx_x,n_p,n_d,n_x");
    println!("# tx_* are 0/1 transmit decisions, n_* are cumulative counts; pred/err in degC");
    println!("# rows with an invalid marker report a failed reading and contribute no observation");
    println!("# radio,tx,<t_ms>,<round>,<seq>,keyframe|sample and # radio,txfail,<t_ms>,<round>,<seq>,<error> report emitted frames");

    let start = Instant::now();
    let mut next_due = start + Duration::from_millis(SAMPLE_PERIOD_MS);
    let mut round: u32 = 0;
    // Observation rounds since the last keyframe; initialized so the first
    // observation of the epoch emits the opening keyframe. Ordinary sample
    // frames do not postpone the next heartbeat: only a keyframe restarts
    // the countdown.
    let mut since_keyframe: u32 = HEARTBEAT_PERIOD;

    loop {
        round += 1;
        let t_ms = (Instant::now() - start).as_millis();
        match sht40::measure(&mut i2c, &delay, sht40::DEFAULT_ADDRESS) {
            Ok(m) => {
                let keyframe_due = since_keyframe >= HEARTBEAT_PERIOD;
                let diagnostics = telemetry
                    .observe_radio(m.temperature_c, keyframe_due)
                    .expect("sensor readings are finite by driver construction");
                let seq = diagnostics.index as u32;
                if keyframe_due {
                    let frame = Frame::keyframe(
                        node_id,
                        CHANNEL_TEMPERATURE,
                        epoch,
                        seq,
                        diagnostics.level,
                    );
                    emit(&mut radio, &frame, t_ms, round, "keyframe");
                    since_keyframe = 0;
                } else if diagnostics.tx_predictive {
                    let frame = Frame::sample(
                        node_id,
                        CHANNEL_TEMPERATURE,
                        epoch,
                        seq,
                        diagnostics.level,
                    );
                    emit(&mut radio, &frame, t_ms, round, "sample");
                    since_keyframe += 1;
                } else {
                    since_keyframe += 1;
                }
                println!(
                    "{t_ms},{round},{:.2},{:.2},{:.2},{:.6},{:.6},{},{},{},{},{},{}",
                    m.temperature_c,
                    m.humidity_pct,
                    diagnostics.quantized,
                    diagnostics.prediction,
                    diagnostics.error,
                    diagnostics.tx_periodic as u8,
                    diagnostics.tx_delta as u8,
                    diagnostics.tx_predictive as u8,
                    diagnostics.n_periodic,
                    diagnostics.n_delta,
                    diagnostics.n_predictive,
                );
            }
            Err(e) => println!("{t_ms},{round},invalid,{e:?}"),
        }

        // Fixed schedule: sleep to the next tick so timestamps drift only by
        // the constant measurement latency, not by accumulated processing.
        sleep_until(&delay, next_due);
        next_due += Duration::from_millis(SAMPLE_PERIOD_MS);
    }
}
