#!/usr/bin/env python3
"""R3 blind GE fit (PREREG_20261123_realtrace.md H_R3): recover the four GE
params (p_gb, p_bg, severity e0=P(loss|good), e1=P(loss|bad)) from passively
observed per-flow retransmission series alone -- no state labels.

Method: per-flow transitions from run lengths (v3 convention), severity from a
differential moment pair (loss rate r and lag-1 pair rate q11) solved in closed
form; validated against forward-backward EM on a random subsample.
"""
import gzip
import json
import math
import random
import struct
import sys

import numpy as np

import analyze_mawi_loss_v3 as v3


def build_series(path):
    max_end = {}
    series = {}
    for data in v3.iter_packets(path):
        r = v3.parse_tcp(data)
        if r is None:
            continue
        key, seq, flags, payload = r
        if payload <= 0 or flags & (v3.SYN | v3.RST | v3.FIN):
            continue
        end = seq + payload
        me = max_end.get(key, 0)
        if me > 0 and me - end > v3.WRAP:
            max_end[key] = end
            me = 0
        if me > 0 and end <= me:
            series.setdefault(key, []).append(1)
        else:
            series.setdefault(key, []).append(0)
            if end > me:
                max_end[key] = end
    return series


def moment_fit(x):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    flips = np.diff(x)
    rc = []  # clean runs (x==0)
    rl = []
    run = 1
    for i in range(1, n):
        if x[i] == x[i - 1]:
            run += 1
        else:
            (rc if x[i - 1] == 0 else rl).append(run)
            run = 1
    (rc if x[-1] == 0 else rl).append(run)
    if not rc or not rl:
        return None
    p_gb = 1.0 / np.mean(rc)
    p_bg = 1.0 / np.mean(rl)
    pi = p_gb / (p_gb + p_bg)
    r = float(x.mean())
    q11 = float((x[:-1] * x[1:]).mean())
    if not (0 < pi < 1) or not (0 < r < 1):
        return None
    A = (1 - pi) * (1 - p_gb)
    B = (1 - pi) * p_gb + pi * (1 - p_bg)
    C = pi * p_bg
    k0 = r / (1 - pi)
    u = pi / (1 - pi)
    a = A * u * u - B * u + C
    b = -2 * A * k0 * u + B * k0
    c = A * k0 * k0 - q11
    sols = []
    if abs(a) < 1e-12:
        if abs(b) < 1e-12:
            return None
        sols = [-c / b]
    else:
        disc = b * b - 4 * a * c
        if disc < 0:
            return None
        sq = math.sqrt(disc)
        sols = [(-b + sq) / (2 * a), (-b - sq) / (2 * a)]
    for e1 in sols:
        e0 = k0 - u * e1
        if 0 <= e0 < e1 <= 1:
            return {"p_gb": p_gb, "p_bg": p_bg, "e0": e0, "e1": e1, "n": n}
    return None


def fb_em(x, iters=60):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    best = None
    rng = random.Random(7)
    for trial in range(4):
        e0 = rng.uniform(0.005, 0.08)
        e1 = rng.uniform(0.3, 0.9)
        t01 = rng.uniform(0.01, 0.2)
        t10 = rng.uniform(0.1, 0.8)
        for _ in range(iters):
            p0 = np.array([1 - t01, t01])
            p1 = np.array([1 - t10, t10])
            emit = np.stack([(1 - e0) * (1 - x) + e0 * ( - (1 - x) ) + e0 * x + (1 - e0) * (1 - x), x]) if False else None
            # emission prob of obs x under each state: state0 Bern(e0), state1 Bern(e1)
            B0 = np.where(x > 0.5, e0, 1 - e0)
            B1 = np.where(x > 0.5, e1, 1 - e1)
            alpha = np.zeros((n, 2))
            scale = np.zeros(n)
            alpha[0] = np.array([0.5 * B0[0], 0.5 * B1[0]])
            scale[0] = alpha[0].sum() or 1e-300
            alpha[0] /= scale[0]
            for t in range(1, n):
                alpha[t] = (alpha[t - 1] @ np.array([[1 - t01, t01], [1 - t10, t10]])) * np.array([B0[t], B1[t]])
                scale[t] = alpha[t].sum() or 1e-300
                alpha[t] /= scale[t]
            beta = np.zeros((n, 2))
            beta[-1] = 1.0
            for t in range(n - 2, -1, -1):
                beta[t] = np.array([[1 - t01, t01], [1 - t10, t10]]) @ (np.array([B0[t + 1], B1[t + 1]]) * beta[t + 1])
                beta[t] /= scale[t + 1]
            gam = alpha * beta
            gam /= gam.sum(axis=1, keepdims=True)
            xi_sum = np.zeros((2, 2))
            T = np.array([[1 - t01, t01], [1 - t10, t10]])
            for t in range(n - 1):
                num = (alpha[t][:, None] * T) * (np.array([B0[t + 1], B1[t + 1]]) * beta[t + 1])[None, :]
                xi_sum += num / (num.sum() or 1e-300)
            t01 = xi_sum[0, 1] / (xi_sum[0].sum() or 1e-300)
            t10 = xi_sum[1, 0] / (xi_sum[1].sum() or 1e-300)
            g0, g1 = gam[:, 0].sum(), gam[:, 1].sum()
            ne0 = float((gam[:, 0] * x).sum() / (g0 or 1e-300))
            ne1 = float((gam[:, 1] * x).sum() / (g1 or 1e-300))
            if ne0 > ne1:  # label switch
                ne0, ne1, t01, t10 = ne1, ne0, t10, t01
            e0, e1 = ne0, ne1
        ll = float(np.log(scale).sum())
        if best is None or ll > best[0]:
            best = (ll, {"p_gb": t01, "p_bg": t10, "e0": e0, "e1": e1})
    return best[1]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data_mawi/201001011400.dump.gz"
    min_pkts = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    series = build_series(path)
    fits = []
    for k, x in series.items():
        if len(x) < min_pkts or sum(x) == 0 or sum(x) == len(x):
            continue
        f = moment_fit(x)
        if f:
            f["flow"] = str(k[0]) + ":" + str(k[1]) + ">" + str(k[3])
            fits.append(f)
    print(f"flows series={len(series)} moment-fitted={len(fits)}", flush=True)

    def q(name, vals):
        vals = sorted(vals)
        print(f"{name}: median={vals[len(vals)//2]:.5f} q25={vals[len(vals)//4]:.5f} "
              f"q75={vals[3*len(vals)//4]:.5f} n={len(vals)}", flush=True)

    q("p_gb", [f["p_gb"] for f in fits])
    q("p_bg", [f["p_bg"] for f in fits])
    q("p_good(success|good)=1-e0", [1 - f["e0"] for f in fits])
    q("p_bad(success|bad)=1-e1", [1 - f["e1"] for f in fits])

    random.seed(20261125)
    sub = random.sample(range(len(fits)), min(40, len(fits)))
    diffs = []
    for i in sub:
        k = fits[i]["flow"]
        x = None
        for kk, xx in series.items():
            if str(kk[0]) + ":" + str(kk[1]) + ">" + str(kk[3]) == k:
                x = xx
                break
        if x is None:
            continue
        em = fb_em(x)
        diffs.append((fits[i], em))
    if diffs:
        d0 = sorted(abs((1 - m["e0"]) - (1 - f["e0"])) for f, m in diffs)
        d1 = sorted(abs((1 - m["e1"]) - (1 - f["e1"])) for f, m in diffs)
        print(f"EM cross-check n={len(diffs)} median|dp_good|={d0[len(d0)//2]:.4f} "
              f"median|dp_bad|={d1[len(d1)//2]:.4f}", flush=True)

    with open("data_mawi/ge_fit_blind_20261125.json", "w") as fh:
        json.dump(fits, fh)
    print("WROTE data_mawi/ge_fit_blind_20261125.json", flush=True)


if __name__ == "__main__":
    main()
