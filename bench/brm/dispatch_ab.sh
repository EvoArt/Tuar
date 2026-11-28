#!/bin/bash
# A/B of the per-call CPU dispatch fix (special functions generic over the FMA strategy): A = a
# build of an earlier commit in $W/twin (git archive + cargo build there), B = the dev build. On
# one node, one after the other:
#   JOB=1 bash tools/cluster/dev.sh bash bench/brm/dispatch_ab.sh OUT
# Prints gradient timings (two rounds), ns per special-function call (both builds, and Julia's
# SpecialFunctions), and whether brm.j and specfun.j print identically with both builds.
set -e
OUT=${1:?out}
W=/scratch/user/J
A=$W/twin/target/release/j
B=./target/release/j
DATA=/scratch/user/pbglm/data
JULIA=~/julia-1.11.1/bin/julia
ENV_PBR=/scratch/user/pbglm/brmcmp/env_pbr
sub() { sed -e "s|@DATA@|$DATA|" -e "s|@ONLY@||" $1 > $W/brm/ab_$$.j; }
{
echo "node: $(hostname) $(lscpu | grep 'Model name' | sed 's/  */ /g')"
echo "A: $(cat $W/twin/COMMIT 2>/dev/null)  B: dev tree"
for round in 1 2; do
  for v in A B; do
    bin=$A; [ $v = B ] && bin=$B
    sub bench/brm/grad.j; $bin $W/brm/ab_$$.j | sed "s/^GRAD J/GRAD $v/"
  done
done
(cd $W/twin && J_NO_AOT=1 cargo test --release -q -p j-vm --lib specfun_speed -- --ignored --nocapture 2>/dev/null | grep SPECFUN | sed 's/^SPECFUN J/SPECFUN A/')
J_NO_AOT=1 cargo test --release -q -p j-vm --lib specfun_speed -- --ignored --nocapture 2>/dev/null | grep SPECFUN | sed 's/^SPECFUN J/SPECFUN B/'
$JULIA --startup-file=no --project=$ENV_PBR bench/brm/specfun.jl
for t in tests/run/j_only/brm.j tests/run/j_only/specfun.j; do
  $A $t > $W/brm/ab_a.out 2>&1
  $B $t > $W/brm/ab_b.out 2>&1
  if cmp -s $W/brm/ab_a.out $W/brm/ab_b.out; then echo "TEST $t identical"; else echo "TEST $t differs"; diff $W/brm/ab_a.out $W/brm/ab_b.out | head -20; fi
done
rm -f $W/brm/ab_$$.j
} | tee $OUT
