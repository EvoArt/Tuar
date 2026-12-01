#!/usr/bin/env python3
"""Summarise a compare.sh output file (RESULT / PAR lines of Tuar and PBR) against brms's recorded
posteriors (PBR's results/v1/brms.json on the cluster).

    python3 bench/brm/compare.py OUT.txt [BRMS.json] > table.md

Per model: mean seconds per chain (warm-up + sampling), Tuar / PBR, the smallest bulk ESS over the
reported parameters per chain-second (ESS/s) for each, mean leapfrog steps per draw, and the
largest |z| of Tuar's posterior means against PBR's and brms's, z = difference / combined Monte Carlo
standard error (sd / sqrt(ESS) each); |z| > 4 is a real disagreement.
"""
import json
import math
import sys
from collections import defaultdict

res = {}
par = defaultdict(dict)
node = ""
for line in open(sys.argv[1]):
    f = line.split()
    if not f:
        continue
    if f[0] == "node:":
        node = line.strip()
    elif f[0] == "RESULT":
        who, name = f[1], f[2]
        vals = [float(v) for v in f[3:]]
        res[(who, name)] = vals
    elif f[0] == "PAR":
        who, name, v = f[1], f[2], f[3]
        par[(who, name)][v] = [float(x) for x in f[4:]]

brms = {}
if len(sys.argv) > 2:
    r = json.load(open(sys.argv[2]))["results"]
    for m in (r.values() if isinstance(r, dict) else r):
        brms[m["name"]] = ({s["variable"]: s for s in m["summary"]}, m)


def maxz(a, b):
    worst, wv = 0.0, ""
    for v, (m1, s1, _, e1, _) in a.items():
        if v not in b:
            continue
        m2, s2, e2 = b[v]
        se = math.sqrt(s1 * s1 / max(e1, 1) + s2 * s2 / max(e2, 1))
        z = abs(m1 - m2) / se if se > 0 else 0.0
        if z > worst:
            worst, wv = z, v
    return worst, wv


def ess_s(p, chain_s, chains=4):
    e = min(v[3] for v in p.values())
    return e / (chain_s * chains)


print(node)
print()
print("| model | Tuar s/chain | PBR s/chain | Tuar/PBR | brms s/chain | Tuar ESS/s | PBR ESS/s | ESS/s Tuar/PBR | leapfrog Tuar / PBR | max z vs PBR | max z vs brms |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for (who, name), v in res.items():
    if who != "Tuar":
        continue
    pj = par[("Tuar", name)]
    jt = v[2]
    row = [name, f"{jt:.3f}"]
    pb = res.get(("PBR", name))
    pp = par.get(("PBR", name), {})
    if pb:
        row += [f"{pb[2]:.3f}", f"{jt / pb[2]:.2f}"]
    else:
        row += ["", ""]
    bt = ""
    if name in brms:
        m = brms[name][1]
        ws = m.get("warmup_s", [])
        ss = m.get("sample_s", [])
        if ws and ss:
            bt = f"{sum(ws[i] + ss[i] for i in range(len(ws))) / len(ws):.3f}"
    row.append(bt)
    ej = ess_s(pj, jt)
    row.append(f"{ej:.0f}")
    if pb and pp:
        ep = ess_s(pp, pb[2])
        row += [f"{ep:.0f}", f"{ej / ep:.2f}"]
    else:
        row += ["", ""]
    lj = v[4] if len(v) > 4 else float("nan")
    lp = pb[4] if pb and len(pb) > 4 else float("nan")
    row.append(f"{lj:.1f} / {lp:.1f}")
    if pp:
        z, w = maxz(pj, {k: (x[0], x[1], x[3]) for k, x in pp.items()})
        row.append(f"{z:.1f} ({w})")
    else:
        row.append("")
    if name in brms:
        bs = brms[name][0]
        z, w = maxz(pj, {k: (s["mean"], s["sd"], s.get("ess_bulk", 1000)) for k, s in bs.items()})
        row.append(f"{z:.1f} ({w})")
    else:
        row.append("")
    print("| " + " | ".join(row) + " |")
