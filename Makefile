.PHONY: build flash check clean setup-vscode-distrorust

export RUSTC_BOOTSTRAP := 1

build:
	cargo build --release

flash:
	cargo run --release

check:
	cargo check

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
