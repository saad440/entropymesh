.PHONY: build flash flash-sender flash-receiver monitor capture check check-all test replay ais transfer cooperative predictor reporting distortion clean setup-vscode-distrorust

export RUSTC_BOOTSTRAP := 1

build:
	cargo build --release

flash:
	cargo run --release

# Builds and flashes the radio sender node onto the board at PORT. This is
# the radio-enabled image (radio feature); the plain `make flash` keeps
# flashing the sensor-only firmware. The trailing --port argument goes to
# the espflash runner.
flash-sender:
	cargo run --release --features radio --bin radio-sender -- --port $(PORT)

# Same as flash-sender for the receiver role, which listens for frames
# from the sender node instead of sampling.
RECEIVER_PORT ?= /dev/ttyACM1
flash-receiver:
	cargo run --release --features radio --bin radio-receiver -- --port $(RECEIVER_PORT)

# Streams serial output from an already flashed board without re-flashing.
# This is a plain port read: espflash's `monitor` subcommand is unusable as a
# live-app console over USB-Serial-JTAG. Its connect-time reset recipes put
# the chip into the ROM download mode (blank output, app dead until the next
# flash), and the no-reset variants keep the app alive but then espflash
# never finishes connecting because it expects a bootloader. A raw read
# attaches instantly and the app resumes printing. Stop with Ctrl+C.
# Override the device with: make monitor PORT=/dev/ttyUSB0
PORT ?= /dev/ttyACM0
# Destination of `make capture` and input of `make replay`.
TRACE ?= output/trace.csv
monitor:
	cat $(PORT)

# Records live serial output to TRACE until interrupted with Ctrl+C: the
# same plain port read as `monitor`, redirected to the gitignored output
# directory. The app prints while no reader is attached, and the stream
# resumes mid-line when the port opens, so the first delivered line is a
# garbled merge of a pre-attach row fragment and the resumed row. The
# pipeline discards bytes up to the first newline to start the file at a
# clean line boundary. Caution: Do not read the port while flashing.
# Usage: make capture [TRACE=<path>]
capture:
	mkdir -p $(dir $(TRACE))
	cat $(PORT) | { IFS= read -r _ || exit 0; cat; } > $(TRACE)

check:
	cargo check

check-all:
	cargo check --workspace

# The estimators live in the `core` workspace member and their tests run on
# the development host. The explicit target overrides the embedded default
# target configured in .cargo/config.toml; override HOST_TARGET when using a
# different host architecture. RUSTC_BOOTSTRAP is dropped for this recipe so
# cargo ignores the embedded-only build-std configuration: rebuilding `core`
# from source for the host would collide with the precompiled standard
# library that the test harness links against.
HOST_TARGET ?= x86_64-unknown-linux-gnu

test:
	env -u RUSTC_BOOTSTRAP cargo test -p entropymesh-core --target $(HOST_TARGET)

# Replays a captured serial trace through the host-side pipeline
# (examples/replay_trace.rs): the raw temperature column is re-quantized,
# all three reporting policies are re-run, the recomputed diagnostics are
# compared against the device-printed columns, and the quantized stream
# gets its entropy / one-step conditional entropy summary. Usage:
# make replay [TRACE=output/trace.csv]; run cargo directly with no path
# argument to read stdin instead.
replay:
	env -u RUSTC_BOOTSTRAP cargo run -p entropymesh-core --target $(HOST_TARGET) --example replay_trace -- $(TRACE)

# Runs the finite-history active information storage experiment
# (examples/active_information_storage.rs) on the development host under the
# same toolchain conditions as `make test`.
ais:
	env -u RUSTC_BOOTSTRAP cargo run -p entropymesh-core --target $(HOST_TARGET) --example active_information_storage

# Runs the transfer-entropy delayed-driver experiment
# (examples/transfer_entropy.rs) on the development host under the same
# toolchain conditions as `make test`.
transfer:
	env -u RUSTC_BOOTSTRAP cargo run -p entropymesh-core --target $(HOST_TARGET) --example transfer_entropy

# Runs the cooperative prediction comparison experiment
# (examples/cooperative_prediction.rs) on the development host under the
# same toolchain conditions as `make test`.
cooperative:
	env -u RUSTC_BOOTSTRAP cargo run -p entropymesh-core --target $(HOST_TARGET) --example cooperative_prediction

# Runs the causal prediction baseline experiment
# (examples/predictor_baseline.rs) on the development host under the same
# toolchain conditions as `make test`.
predictor:
	env -u RUSTC_BOOTSTRAP cargo run -p entropymesh-core --target $(HOST_TARGET) --example predictor_baseline

# Runs the reporting-policy comparison experiment
# (examples/reporting_comparison.rs) on the development host under the same
# toolchain conditions as `make test`.
reporting:
	env -u RUSTC_BOOTSTRAP cargo run -p entropymesh-core --target $(HOST_TARGET) --example reporting_comparison

# Runs the operational communication-distortion experiment
# (examples/communication_distortion.rs) on the development host under the
# same toolchain conditions as `make test`.
distortion:
	env -u RUSTC_BOOTSTRAP cargo run -p entropymesh-core --target $(HOST_TARGET) --example communication_distortion

clean:
	cargo clean

setup-vscode-distrorust:
	mkdir -p .vscode
	@if [ -e .vscode/settings.json ] || [ -L .vscode/settings.json ]; then \
		echo "Existing VS Code settings preserved."; \
		echo "Merge settings from contrib/vscode/settings.json manually."; \
	else \
		cp contrib/vscode/settings.json .vscode/settings.json && \
		echo "VS Code settings for distribution-managed Rust have been installed."; \
	fi
