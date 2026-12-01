#!/bin/bash
# A/B of Tuar built for baseline x86-64 (A, the dev build) against Tuar built for the node's CPU
# (B, -C target-cpu=skylake-avx512, built into $W/target-skx), on one node, one after the other:
#   JOB=1 bash tools/cluster/dev.sh bash bench/brm/native_ab.sh OUT
# Prints the gradient timings, the 15 brm models, a few general kernel benchmarks, and whether
# the pinned brm test prints identically with both builds.
set -e
OUT=${1:?out}
W=/scratch/user/J
A=./target/release/tuar
B=$W/target-skx/x86_64-unknown-linux-gnu/release/tuar
DATA=/scratch/user/pbglm/data
sub() { sed -e "s|@DATA@|$DATA|" -e "s|@ONLY@||" $1 > $W/brm/ab_$$.tuar; }
{
echo "node: $(hostname) $(lscpu | grep 'Model name' | sed 's/  */ /g')"
for round in 1 2; do
  for v in A B; do
    bin=$A; [ $v = B ] && bin=$B
    sub bench/brm/grad.tuar; $bin $W/brm/ab_$$.tuar | sed "s/^GRAD Tuar/GRAD $v/"
  done
done
for v in A B; do
  bin=$A; [ $v = B ] && bin=$B
  sub bench/brm/run_tuar.tuar; $bin $W/brm/ab_$$.tuar | grep RESULT | sed "s/^RESULT Tuar/RESULT $v/"
  for k in array_loop array_mix linalg rwmh scalar_loop stats_builtins; do
    $bin bench/$k.tuar | grep RESULT | sed "s/^RESULT/KERNEL $v/"
  done
done
$A tests/run/tuar_only/brm.tuar > $W/brm/ab_a.out 2>&1
$B tests/run/tuar_only/brm.tuar > $W/brm/ab_b.out 2>&1
if cmp -s $W/brm/ab_a.out $W/brm/ab_b.out; then echo "TEST identical"; else echo "TEST differs"; diff $W/brm/ab_a.out $W/brm/ab_b.out | head -20; fi
rm -f $W/brm/ab_$$.tuar
} | tee $OUT
