#!/bin/bash
# HEAD natively and in wasm on one the cluster node. The wasm modules are built on workstation (the cluster has no
# wasm target); Node is an existing conda environment's (v16). Run from the repo root.
set -euo pipefail
A=${CLUSTER_HOST:-user@cluster}; T=${workstation_HOST:-workstation}
W=/scratch/user/J; D=$W/wasmproto; REV=$(git rev-parse --short HEAD)
NODE=${NODE:-/scratch/user/miniforge3/envs/sassjs/bin/node}
TMP=$(mktemp -d)
scp -q "$T:wasm-proto/src/target/wasm32-wasip1/release/tuar_wasm.wasm" "$T:wasm-proto/src/target/proxy/wasm32-wasip1/release/proxy.wasm" "$TMP/"
git archive --format=tar HEAD | ssh "$A" "mkdir -p $D/src && tar -x -C $D/src"
tar -cf - tools/wasm crates/tuar-notebook/web/wasi.js | ssh "$A" "tar -xf - -C $D/src"
scp -q "$TMP"/*.wasm "$A:$D/"
ssh "$A" "cd $D/src && ~/.cargo/bin/cargo build --release -q -j 2 2>&1 | grep -E '^error' -A5; ./target/release/tuar --version"
ssh "$A" "cd $D/src && sbatch --parsable --nice=50 --export=ALL,REV=$REV,WASMDIR=$D,NODE=$NODE tools/wasm/bench/cluster.sbatch"
