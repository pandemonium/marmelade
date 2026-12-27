zed_extensions := if os() == "macos" {
    home_directory() / "Library/Application Support/Zed/extensions/installed"
} else {
    data_local_directory() / "zed/extensions/installed"
}

_default:
    @just --list

# Put `lady` on PATH and the extension in Zed
install: install-lady install-zed

# Install the toolchain: compiler, standard library, runtime and language server
install-lady:
    cargo install --path cli --locked

# Install the Zed extension, replacing an earlier copy; restart Zed afterwards
install-zed:
    mkdir -p "{{ zed_extensions }}/marmelade"
    rsync -a --delete --exclude target editors/zed/ "{{ zed_extensions }}/marmelade/"

# Rebuild the Zed extension's checked-in wasm after editing editors/zed/src
extension:
    cargo build --manifest-path editors/zed/Cargo.toml --release --target wasm32-wasip2
    cp editors/zed/target/wasm32-wasip2/release/marmelade_zed.wasm editors/zed/extension.wasm
