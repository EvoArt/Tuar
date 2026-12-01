#!/bin/bash
# Usage: bench/t0/min3.sh <j-binary> [runs]: T0 micro-benchmarks, minimum over runs.
J=${1:-./target/release/tuar}; N=${2:-3}
DIR=$(cd "$(dirname "$0")" && pwd)
for i in $(seq 1 "$N"); do TUAR_JIT=off "$J" "$DIR/micro.tuar"; done |
    awk '{ if (!($1 in m) || $2 < m[$1]) m[$1] = $2; if (!($1 in o)) { o[$1] = ++k; n[k] = $1 } }
         END { for (i = 1; i <= k; i++) printf "%-14s %7.1f ns\n", n[i], m[n[i]] }'
