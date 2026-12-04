.PHONY: build flash monitor check check-all test ais predictor reporting distortion clean setup-vscode-distrorust

export RUSTC_BOOTSTRAP := 1

build:
	cargo build --release

flash:
	cargo run --release

# Streams serial output from an already flashed board without re-flashing.
# This is a plain port read: espflash's `monitor` subcommand is unusable as a
# live-app console over USB-Serial-JTAG. Its connect-time reset recipes put
# the chip into the ROM download mode (blank output, app dead until the next
# flash), and the no-reset variants keep the app alive but then espflash
# never finishes connecting because it expects a bootloader. A raw read
# attaches instantly and the app resumes printing. Stop with Ctrl+C.
# Override the device with: make monitor PORT=/dev/ttyUSB0
PORT ?= /dev/ttyACM0
monitor:
	cat $(PORT)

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

# Runs the finite-history active information storage experiment
# (examples/active_information_storage.rs) on the development host under the
# same toolchain conditions as `make test`.
ais:
	env -u RUSTC_BOOTSTRAP cargo run -p entropymesh-core --target $(HOST_TARGET) --example active_information_storage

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
