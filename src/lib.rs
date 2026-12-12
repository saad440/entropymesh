#![no_std]

//! Platform-side support code for the EntropyMesh firmware.
//!
//! The measurement, prediction and information estimators live in the
//! `entropymesh-core` workspace member.
//! This library holds device-specific parts such as sensor drivers.

pub mod sht40;
pub mod telemetry;

// Radio transport seam for the node-to-node link, compiled only into the
// radio-enabled firmware images. `alloc` backs the transport's frame
// buffers on the device heap.
#[cfg(feature = "radio")]
pub mod radio;
#[cfg(feature = "radio")]
extern crate alloc;
