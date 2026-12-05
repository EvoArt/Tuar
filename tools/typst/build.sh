#!/bin/bash
# Build the Tuar Typst plugin and assemble the package:
#     bash tools/typst/build.sh [out-dir]       (default target/typst/tuar)
# Then either copy tuar.typ and tuar.wasm beside a document and `#import "tuar.typ": tuar`, or
# install the directory as a local package, e.g. on Linux
#     cp -r target/typst/tuar ~/.local/share/typst/packages/local/tuar/0.1.0
# (Windows: %APPDATA%\typst\packages\local\tuar\0.1.0) and `#import "@local/tuar:0.1.0": tuar`.
#
# The module is pre-initialised with the standard library loaded (tools/typst/snapshot, Wizer),
# which saves about a second per compile. TUAR_TYPST_SNAPSHOT=0 skips that step.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:-target/typst/tuar}
rustup target add wasm32-unknown-unknown >/dev/null 2>&1 || true
# no debug info: it would triple the module's size
CARGO_PROFILE_RELEASE_DEBUG=false CARGO_PROFILE_RELEASE_STRIP=true \
    cargo build --release -p tuar-typst --target wasm32-unknown-unknown
mkdir -p "$OUT"
WASM=target/wasm32-unknown-unknown/release/tuar_typst.wasm
if [ "${TUAR_TYPST_SNAPSHOT:-1}" != 0 ]; then
    cargo run --release --manifest-path tools/typst/snapshot/Cargo.toml \
        --target-dir target/typst-snapshot -- "$WASM" "$OUT/tuar.wasm"
else
    cp "$WASM" "$OUT/tuar.wasm"
fi
cp tools/typst/tuar.typ tools/typst/typst.toml "$OUT/"
ls -la "$OUT"
