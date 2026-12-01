#!/bin/bash
# Benchmark Tuar compiled into an R package against R and Tuar's JIT (one SLURM job, same node).
#   JOB=1 bash tools/cluster/dev.sh bash bench/aot/run.sh
set -euo pipefail
W=/scratch/user/J
export PATH=$W/renv/bin:$PATH
export RLIB=$W/rlib-aot
mkdir -p "$RLIB"
./target/release/tuar build --r examples/rpkg/tuarkernels >/dev/null
R CMD INSTALL -l "$RLIB" examples/rpkg/tuarkernels >/dev/null 2>&1
echo "# node $(hostname) $(date -u +%FT%TZ) commit $(git rev-parse --short HEAD 2>/dev/null || echo dev)"
Rscript bench/aot/bench.R
./target/release/tuar bench/aot/bench.tuar
