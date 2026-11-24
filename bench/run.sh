#!/bin/bash
# Usage: bench/run.sh <j-binary> <julia-binary> <out.csv> [reps]
# Runs every bench/*.j with both J and Julia; records cold wall time and kernel time.
set -u
J=${1:?j binary}; JL=${2:?julia binary}; OUT=${3:?output csv}; REPS=${4:-3}
DIR=$(cd "$(dirname "$0")" && pwd)
now() { date +%s.%N; }
host=$(hostname); jlv=$("$JL" --version | awk '{print $3}'); jv=$("$J" --version | awk '{print $3}')
echo "bench,lang,rep,cold_wall_s,kernel_s,result,host,version" > "$OUT"
run_one() { # name lang rep cmd...
    local name=$1 lang=$2 rep=$3; shift 3
    local t0 t1 out line wall k r v
    t0=$(now); out=$("$@" 2>&1); t1=$(now)
    wall=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.4f", b-a}')
    line=$(echo "$out" | grep '^RESULT' | tail -1)
    k=$(echo "$line" | awk '{print $3}'); r=$(echo "$line" | awk '{print $4}')
    [ -z "$line" ] && { k=NA; r="FAILED:$(echo "$out" | tail -1 | tr ',' ';' | cut -c1-80)"; }
    if [ "$lang" = j ]; then v=$jv; else v=$jlv; fi
    echo "$name,$lang,$rep,$wall,$k,$r,$host,$v" >> "$OUT"
}
for rep in $(seq 1 "$REPS"); do
    run_one startup j "$rep" "$J" -e 'nothing'
    run_one startup julia "$rep" "$JL" --startup-file=no -e 'nothing'
    for f in "$DIR"/*.j; do
        name=$(basename "$f" .j)
        run_one "$name" j "$rep" "$J" "$f"
        run_one "$name" julia "$rep" "$JL" --startup-file=no "$f"
    done
done
echo "wrote $OUT"
