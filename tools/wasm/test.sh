#!/bin/bash
# Build the wasm modules (the browser's and the Typst plugin) and run the test programs in them:
#     bash tools/wasm/test.sh
# Needs Node 22. Set NODE to use one that is not first on the path.
set -euo pipefail
cd "$(dirname "$0")/../.."
source tools/wasm/env.sh
rustup target add wasm32-wasip1 wasm32-unknown-unknown >/dev/null 2>&1 || true
cargo build --release -p tuar-wasm --target wasm32-wasip1
cargo build --release -p tuar-typst --target wasm32-unknown-unknown
"${NODE:-node}" --no-warnings tools/wasm/test.mjs "${CARGO_TARGET_DIR:-target}/wasm32-wasip1/release/tuar_wasm.wasm" \
    --typst "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/tuar_typst.wasm"
