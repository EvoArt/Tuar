#!/bin/bash
# CmdStan's NUTS on the benchmark models: 1000 warm-up and 1000 kept iterations, adapt delta 0.8,
# one chain. Appends `stan,model,seed,seconds,leapfrogs,gradient_us` to <out>/results.csv, where
# seconds is CmdStan's warm-up + sampling time and gradient_us its sampling time over the
# sampling phase's leapfrog steps; writes the reported parameters to <out>/stan-<model>-<seed>.csv.
#     bash run_stan.sh <out dir> <seed> <dir with the compiled models and JSON data>
set -euo pipefail
OUT=$1; SEED=$2; BIN=$3
declare -A PARAMS=([cafes]="a b sigma sigma_cafe.1" [chimps]="a_bar sigma_a sigma_g b.1" [glmm]="alpha beta sigma z.1")
for m in cafes chimps glmm; do
  csv=$BIN/$m-$SEED-out.csv
  "$BIN/$m" sample num_warmup=1000 num_samples=1000 adapt delta=0.8 data file="$BIN/$m.json" \
    output file="$csv" refresh=0 random seed="$SEED" > /dev/null
  python3 - "$csv" "$OUT" "$m" "$SEED" ${PARAMS[$m]} <<'PY'
import sys
csv, out, m, seed, params = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
warm = samp = None
rows = []
header = None
for line in open(csv):
    if line.startswith('#'):
        if 'Elapsed Time' in line or '(Warm-up)' in line:
            warm = float(line.split(':')[-1].split()[0]) if 'Elapsed' in line else float(line.split()[1])
        elif '(Sampling)' in line:
            samp = float(line.split()[1])
        continue
    f = line.strip().split(',')
    if header is None:
        header = f
    else:
        rows.append(f)
steps = [int(float(r[header.index('n_leapfrog__')])) for r in rows]
cols = [header.index(p) for p in params]
names = {'a_bar': 'ā', 'sigma': 'σ', 'sigma_a': 'σ_a', 'sigma_g': 'σ_g', 'alpha': 'α', 'beta': 'β',
         'sigma_cafe.1': 'σ_cafe[1]', 'b.1': 'b[1]', 'z.1': 'z[1]'}
with open('%s/stan-%s-%s.csv' % (out, m, seed), 'w') as io:
    io.write(','.join(names.get(p, p) for p in params) + '\n')
    for r in rows:
        io.write(','.join(r[c] for c in cols) + '\n')
with open('%s/results.csv' % out, 'a') as io:
    io.write('stan,%s,%s,%r,%d,%r\n' % (m, seed, warm + samp, sum(steps), 1e6 * samp / sum(steps)))
print('%s: %.2f s, %d leapfrog steps, gradient %.2f us' % (m, warm + samp, sum(steps), 1e6 * samp / sum(steps)))
PY
done
