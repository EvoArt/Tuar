#!/bin/bash
# Run a benchmark script (default run_j.j) on the cluster's benchmark data from the dev checkout:
#   bash bench/brm/run_j.sh [SCRIPT=bench/brm/run_j.j] [models...]
set -e
DATA=/scratch/user/pbglm/data
S=bench/brm/run_j.j
case "${1:-}" in *.j) S=$1; shift ;; esac
mkdir -p ../brm
TMP=../brm/run_$$.j
sed -e "s|@DATA@|$DATA|" -e "s|@ONLY@|$*|" $S > $TMP
echo "node: $(hostname) cpus: $(nproc) $(lscpu | grep 'Model name' | sed 's/  */ /g')"
./target/release/j $TMP
rm -f $TMP
