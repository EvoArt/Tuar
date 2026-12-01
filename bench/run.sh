#!/bin/bash
# Usage: bench/run.sh <j-binary> <julia-binary> <out.csv> [reps]
# Runs every bench/*.tuar with Tuar (automatic tiering), Tuar with the JIT off (lang j_t0: the interpreter
# alone) and Julia; records cold wall time, kernel time, first-call time and peak memory.
set -u
J=${1:?tuar binary}; JL=${2:?julia binary}; OUT=${3:?output csv}; REPS=${4:-3}
DIR=$(cd "$(dirname "$0")" && pwd)
now() { date +%s.%N; }
host=$(hostname); jlv=$("$JL" --version | awk '{print $3}'); jv=$("$J" --version | awk '{print $3}')
# peak resident memory via GNU time, where available
PEAK=""
if [ -x /usr/bin/time ] && /usr/bin/time -f "%M" true >/dev/null 2>&1; then PEAK=/usr/bin/time; fi
echo "bench,lang,rep,cold_wall_s,kernel_s,result,first_s,peak_kb,host,version" > "$OUT"
run_one() { # name lang rep cmd...
    local name=$1 lang=$2 rep=$3; shift 3
    local t0 t1 out line wall k r f m v
    t0=$(now)
    if [ -n "$PEAK" ]; then out=$("$PEAK" -f "PEAKKB %M" "$@" 2>&1); else out=$("$@" 2>&1); fi
    t1=$(now)
    wall=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.4f", b-a}')
    line=$(echo "$out" | grep '^RESULT' | tail -1)
    k=$(echo "$line" | awk '{print $3}'); r=$(echo "$line" | awk '{print $4}'); f=$(echo "$line" | awk '{print $5}')
    m=$(echo "$out" | grep '^PEAKKB' | tail -1 | awk '{print $2}')
    [ -z "$line" ] && { k=NA; r="FAILED:$(echo "$out" | grep -v '^PEAKKB' | tail -1 | tr ',' ';' | cut -c1-80)"; }
    [ "$name" = startup ] && r=NA
    if [ "$lang" = julia ]; then v=$jlv; else v=$jv; fi
    echo "$name,$lang,$rep,$wall,$k,$r,${f:-NA},${m:-NA},$host,$v" >> "$OUT"
}
for rep in $(seq 1 "$REPS"); do
    run_one startup j "$rep" "$J" -e 'nothing'
    run_one startup julia "$rep" "$JL" --startup-file=no -e 'nothing'
    for f in "$DIR"/*.tuar; do
        name=$(basename "$f" .tuar)
        run_one "$name" j "$rep" "$J" "$f"
        run_one "$name" j_t0 "$rep" env TUAR_JIT=off "$J" "$f"
        run_one "$name" julia "$rep" "$JL" --startup-file=no "$f"
    done
done
echo "wrote $OUT"
