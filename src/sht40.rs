//! Minimal SHT40 temperature/humidity sensor driver.
//!
//! Implements the Sensirion SHT4x single-shot high-precision measurement
//! command, the serial-number read, the Sensirion CRC-8 data-word check and
//! the datasheet signal conversion directly on top of the esp-hal I2C master
//! driver. The fixed 7-bit address 0x44 is the default for SHT4x parts
//! without address selection.

use esp_hal::delay::Delay;
use esp_hal::i2c::master::{Error, I2c};
use esp_hal::DriverMode;

/// Default 7-bit I2C address of the SHT4x family.
pub const DEFAULT_ADDRESS: u8 = 0x44;

/// Single-shot measurement, high repeatability (temperature + humidity).
const CMD_MEASURE_HIGH: u8 = 0xFD;

/// Read out the 32-bit serial number.
const CMD_READ_SERIAL: u8 = 0x89;

/// Maximum high-repeatability measurement time is ~8.3 ms per datasheet;
/// wait longer so a read never overtakes the conversion in progress.
const MEASURE_DELAY_MS: u32 = 12;

/// Wait for the serial-number readout (~1 ms per datasheet).
const SERIAL_DELAY_MS: u32 = 2;

/// Sensirion CRC-8: polynomial x^8 + x^5 + x^4 + 1 (0x31), initial value
/// 0xFF, most-significant bit first, no final XOR.
const CRC8_POLYNOMIAL: u8 = 0x31;
const CRC8_INITIAL: u8 = 0xFF;

/// One completed SHT40 measurement in physical units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Measurement {
    /// Temperature in degrees Celsius.
    pub temperature_c: f64,
    /// Relative humidity in percent, clamped to the valid range 0..=100.
    pub humidity_pct: f64,
}

/// Why an SHT40 transaction did not yield a usable measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadingError {
    /// The I2C transaction itself failed (device absent, wiring, bus stall).
    Bus(Error),
    /// The device answered but a data word failed the CRC-8 check.
    Crc,
}

impl From<Error> for ReadingError {
    fn from(value: Error) -> Self {
        ReadingError::Bus(value)
    }
}

/// CRC-8 checksum as specified for SHT4x data words.
fn crc8(data: &[u8]) -> u8 {
    let mut crc = CRC8_INITIAL;
    for &byte in data {
        crc ^= byte;
        for _ in 0..8 {
            crc = if crc & 0x80 != 0 {
                (crc << 1) ^ CRC8_POLYNOMIAL
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// Validates the CRC-8 of both 16-bit data words in a 6-byte readout.
fn check_data_words(data: &[u8; 6]) -> Result<(), ReadingError> {
    let (words, _) = data.as_chunks::<3>();
    for word in words {
        if crc8(&word[..2]) != word[2] {
            return Err(ReadingError::Crc);
        }
    }
    Ok(())
}

/// Triggers a high-precision measurement and returns the converted result.
///
/// The call blocks for roughly the conversion time (~12 ms).
pub fn measure<Dm: DriverMode>(
    i2c: &mut I2c<'_, Dm>,
    delay: &Delay,
    address: u8,
) -> Result<Measurement, ReadingError> {
    i2c.write(address, &[CMD_MEASURE_HIGH])?;
    delay.delay_millis(MEASURE_DELAY_MS);

    let mut data = [0u8; 6];
    i2c.read(address, &mut data)?;
    check_data_words(&data)?;

    let raw_temperature = u16::from_be_bytes([data[0], data[1]]);
    let raw_humidity = u16::from_be_bytes([data[3], data[4]]);

    // Datasheet "Signal Conversion":
    // T [degC] = -45 + 175 * S_T / 65535
    // RH [%]   =  -6 + 125 * S_RH / 65535, clamped to 0..=100.
    let temperature_c = -45.0 + 175.0 * f64::from(raw_temperature) / 65535.0;
    let humidity_pct = (-6.0 + 125.0 * f64::from(raw_humidity) / 65535.0).clamp(0.0, 100.0);

    Ok(Measurement {
        temperature_c,
        humidity_pct,
    })
}

/// Reads the 32-bit sensor serial number.
pub fn read_serial_number<Dm: DriverMode>(
    i2c: &mut I2c<'_, Dm>,
    delay: &Delay,
    address: u8,
) -> Result<u32, ReadingError> {
    i2c.write(address, &[CMD_READ_SERIAL])?;
    delay.delay_millis(SERIAL_DELAY_MS);

    let mut data = [0u8; 6];
    i2c.read(address, &mut data)?;
    check_data_words(&data)?;

    Ok(u32::from_be_bytes([data[0], data[1], data[3], data[4]]))
}
