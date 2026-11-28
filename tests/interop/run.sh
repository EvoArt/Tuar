#!/bin/bash
# Interop tests (docs/interop.md): J calling Julia, Julia calling J (JCall.jl), R calling J
# (the JCall R package). Not part of `cargo test` (they need Julia and R).
#
#   bash tests/interop/run.sh [j] [julia] [r]       # default: all three
#
# Environment: J (the j binary, default target/release/j), JCALL_LIB (the jembed library,
# default next to it), JULIA (default julia), RSCRIPT / RCMD (default Rscript / R),
# WORK (scratch directory for the Julia environment and R library, default target/interop).
set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT=$(pwd -W 2>/dev/null || pwd)   # a native path: R on Windows cannot read /c/...
EXE=""; LIB=libjembed.so
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) EXE=.exe; LIB=jembed.dll ;; Darwin) LIB=libjembed.dylib ;; esac
J=${J:-target/release/j$EXE}
export JCALL_LIB=${JCALL_LIB:-$ROOT/$(dirname "$J")/$LIB}
JULIA=${JULIA:-julia}
WORK=${WORK:-target/interop}
mkdir -p "$WORK"
WHAT=${*:-j julia r}
fail=0

for w in $WHAT; do
    case $w in
    j)
        echo "== J calling Julia"
        if "$J" tests/interop/julia_from_j.j > "$WORK/julia_from_j.txt" 2>&1 && diff -u tests/interop/julia_from_j.out "$WORK/julia_from_j.txt"; then
            echo "ok"
        else
            echo "FAILED (output in $WORK/julia_from_j.txt)"; fail=1
        fi ;;
    julia)
        echo "== Julia calling J (JCall.jl)"
        env=$WORK/jcallenv
        "$JULIA" --startup-file=no --project="$env" -e 'using Pkg; Pkg.develop(path="interop/JCall.jl"); Pkg.add("Test")' > "$WORK/jcallenv.log" 2>&1
        "$JULIA" --startup-file=no --project="$env" interop/JCall.jl/test/runtests.jl || fail=1 ;;
    r)
        echo "== R calling J (JCall)"
        lib=$WORK/rlib; mkdir -p "$lib"
        "${RCMD:-R}" CMD INSTALL -l "$lib" interop/R/JCall > "$WORK/rinstall.log" 2>&1 || { echo "R CMD INSTALL failed: $WORK/rinstall.log"; fail=1; continue; }
        (cd interop/R/JCall/tests && R_LIBS="$ROOT/$lib" "${RSCRIPT:-Rscript}" test-basic.R) || fail=1 ;;
    *) echo "unknown suite $w"; fail=1 ;;
    esac
done
exit $fail
