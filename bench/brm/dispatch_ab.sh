#!/bin/bash
# A/B of the per-call CPU dispatch fix (special functions generic over the FMA strategy): A = a
# build of an earlier commit in $W/twin (git archive + cargo build there), B = the dev build. On
# one node, one after the other:
#   JOB=1 bash tools/cluster/dev.sh bash bench/brm/dispatch_ab.sh OUT
# Prints gradient timings (two rounds), ns per special-function call (both builds, and Julia's
# SpecialFunctions), and whether brm.tuar and specfun.tuar print identically with both builds.
set -e
OUT=${1:?out}
W=/scratch/user/J
A=$W/twin/target/release/tuar
B=./target/release/tuar
DATA=/scratch/user/pbglm/data
JULIA=~/julia-1.11.1/bin/julia
ENV_PBR=/scratch/user/pbglm/brmcmp/env_pbr
sub() { sed -e "s|@DATA@|$DATA|" -e "s|@ONLY@||" $1 > $W/brm/ab_$$.tuar; }
{
echo "node: $(hostname) $(lscpu | grep 'Model name' | sed 's/  */ /g')"
echo "A: $(cat $W/twin/COMMIT 2>/dev/null)  B: dev tree"
for round in 1 2; do
  for v in A B; do
    bin=$A; [ $v = B ] && bin=$B
    sub bench/brm/grad.tuar; $bin $W/brm/ab_$$.tuar | sed "s/^GRAD Tuar/GRAD $v/"
  done
done
(cd $W/twin && TUAR_NO_AOT=1 cargo test --release -q -p tuar-vm --lib specfun_speed -- --ignored --nocapture 2>/dev/null | grep SPECFUN | sed 's/^SPECFUN Tuar/SPECFUN A/')
TUAR_NO_AOT=1 cargo test --release -q -p tuar-vm --lib specfun_speed -- --ignored --nocapture 2>/dev/null | grep SPECFUN | sed 's/^SPECFUN Tuar/SPECFUN B/'
$JULIA --startup-file=no --project=$ENV_PBR bench/brm/specfun.jl
for t in tests/run/tuar_only/brm.tuar tests/run/tuar_only/specfun.tuar; do
  $A $t > $W/brm/ab_a.out 2>&1
  $B $t > $W/brm/ab_b.out 2>&1
  if cmp -s $W/brm/ab_a.out $W/brm/ab_b.out; then echo "TEST $t identical"; else echo "TEST $t differs"; diff $W/brm/ab_a.out $W/brm/ab_b.out | head -20; fi
done
rm -f $W/brm/ab_$$.tuar
} | tee $OUT
