#!/bin/bash
# Run a benchmark script (default run_tuar.tuar) on the cluster's benchmark data from the dev checkout:
#   bash bench/brm/run_tuar.sh [SCRIPT=bench/brm/run_tuar.tuar] [models...]
set -e
DATA=/scratch/user/pbglm/data
S=bench/brm/run_tuar.tuar
case "${1:-}" in *.tuar) S=$1; shift ;; esac
mkdir -p ../brm
TMP=../brm/run_$$.tuar
sed -e "s|@DATA@|$DATA|" -e "s|@ONLY@|$*|" $S > $TMP
echo "node: $(hostname) cpus: $(nproc) $(lscpu | grep 'Model name' | sed 's/  */ /g')"
./target/release/tuar $TMP
rm -f $TMP
