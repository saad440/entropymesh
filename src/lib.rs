#![no_std]

//! Platform-side support code for the EntropyMesh firmware.
//!
//! The measurement, prediction and information estimators live in the
//! `entropymesh-core` workspace member.
//! This library holds device-specific parts such as sensor drivers.

pub mod sht40;
pub mod telemetry;
