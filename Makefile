.PHONY: build flash check check-all test clean setup-vscode-distrorust

export RUSTC_BOOTSTRAP := 1

build:
	cargo build --release

flash:
	cargo run --release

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
