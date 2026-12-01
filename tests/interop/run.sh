#!/bin/bash
# Interop tests (docs/interop.md): Tuar calling Julia, Julia calling Tuar (TuarCall.jl), R calling Tuar
# (the TuarCall R package). Not part of `cargo test` (they need Julia and R).
#
#   bash tests/interop/run.sh [j] [julia] [r]       # default: all three
#
# Environment: J (the tuar binary, default target/release/tuar), TUARCALL_LIB (the tuarembed library,
# default next to it), JULIA (default julia), RSCRIPT / RCMD (default Rscript / R),
# WORK (scratch directory for the Julia environment and R library, default target/interop).
set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd -W 2>/dev/null || pwd)   # a native path: R on Windows cannot read /c/...
EXE=""; LIB=libtuarembed.so
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) EXE=.exe; LIB=tuarembed.dll ;; Darwin) LIB=libtuarembed.dylib ;; esac
J=${J:-target/release/tuar$EXE}
export TUARCALL_LIB=${TUARCALL_LIB:-$ROOT/$(dirname "$J")/$LIB}
JULIA=${JULIA:-julia}
WORK=${WORK:-target/interop}
mkdir -p "$WORK"
WHAT=${*:-j julia r}
fail=0

for w in $WHAT; do
    case $w in
    j)
        echo "== Tuar calling Julia"
        if "$J" tests/interop/julia_from_tuar.tuar > "$WORK/julia_from_tuar.txt" 2>&1 && diff -u tests/interop/julia_from_tuar.out "$WORK/julia_from_tuar.txt"; then
            echo "ok"
        else
            echo "FAILED (output in $WORK/julia_from_tuar.txt)"; fail=1
        fi ;;
    julia)
        echo "== Julia calling Tuar (TuarCall.jl)"
        env=$WORK/jcallenv
        "$JULIA" --startup-file=no --project="$env" -e 'using Pkg; Pkg.develop(path="interop/TuarCall.jl"); Pkg.add("Test")' > "$WORK/jcallenv.log" 2>&1
        "$JULIA" --startup-file=no --project="$env" interop/TuarCall.jl/test/runtests.jl || fail=1 ;;
    r)
        echo "== R calling Tuar (TuarCall)"
        lib=$WORK/rlib; mkdir -p "$lib"
        "${RCMD:-R}" CMD INSTALL -l "$lib" interop/R/TuarCall > "$WORK/rinstall.log" 2>&1 || { echo "R CMD INSTALL failed: $WORK/rinstall.log"; fail=1; continue; }
        (cd interop/R/TuarCall/tests && R_LIBS="$ROOT/$lib" "${RSCRIPT:-Rscript}" test-basic.R) || fail=1 ;;
    *) echo "unknown suite $w"; fail=1 ;;
    esac
done
exit $fail
