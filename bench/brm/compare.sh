#!/bin/bash
# Tuar's brm, then PracticalBayesianRegression.jl, on the same node one after the other (inside a
# 2-CPU job: both run 2 chains at a time, each chain on its own core):
#   JOB=1 bash tools/cluster/dev.sh bash bench/brm/compare.sh OUT [models...]
set -e
OUT=${1:?out}; shift
bash bench/brm/run_tuar.sh bench/brm/grad.tuar | tee $OUT
bash bench/brm/run_tuar.sh "$@" | tee -a $OUT
$HOME/julia-1.12.7/bin/julia -t 2 --project=$HOME/pbglm/brmcmp/env_pbr bench/brm/run_pbr.jl $HOME/pbglm/data "$@" 2>&1 | tee -a $OUT
