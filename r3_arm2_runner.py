#!/usr/bin/env python3
"""R3 Arm 2 (PREREG_20261123_realtrace.md): per-source GE params sampled from the
blind-fitted flow distribution (heterogeneous channel), paired grid betas {0.1,0.2}.
Policy knows per-source severity (consistent with stated input model p_i)."""
import json

import numpy as np

import scheduler_v3 as s3

FITS = json.load(open("data_mawi/ge_fit_blind_20261125.json"))
BETAS = (0.1, 0.2)
POLICIES = ("aoi_blind", "aoi_ca", "waoi_ca", "fieldw_ca", "fieldw_blind", "random")


def make_het(seed, N, sigma, rng):
    H, w = s3.make_world(seed, N, sigma)
    picks = [FITS[int(rng.integers(len(FITS)))] for _ in range(N)]
    pg = np.array([p["p_gb"] for p in picks])
    pb = np.array([p["p_bg"] for p in picks])
    sg = np.array([1 - p["e0"] for p in picks])
    sb = np.array([1 - p["e1"] for p in picks])
    T = 5000
    ch = np.zeros((T, N), dtype=np.uint8)
    ch[0] = (rng.random(N) < pb / (pb + pg)).astype(np.uint8)
    for t in range(1, T):
        u = rng.random(N)
        prev = ch[t - 1]
        ch[t] = np.where(prev == 1, (u >= pg).astype(np.uint8), (u < pb).astype(np.uint8))
    p_tab = np.where(ch == 1, 1.0, 0.0) * sg + np.where(ch == 1, 0.0, 1.0) * sb
    u_succ = rng.random((T, N))
    return H, w, ch, p_tab, u_succ


def run_policy(pol, H, w, p_tab, u_succ, beta):
    Tn, N = u_succ.shape
    d = 0.5 ** (1.0 / H)
    a = np.ones(N)
    last_obs = np.zeros(N, dtype=np.int64)
    k = max(1, int(np.ceil(N * beta)))
    rng = np.random.default_rng(12345 + N + (0 if pol != "random" else 1))
    util_sum = 0.0
    for t in range(Tn):
        age = (t - last_obs).astype(np.float64)
        p_cur = p_tab[t]
        if pol == "aoi_blind":
            score = age
        elif pol == "aoi_ca":
            score = age * p_cur
        elif pol == "waoi_ca":
            score = w * age * p_cur
        elif pol == "fieldw_ca":
            score = w * (1.0 - a) * p_cur
        elif pol == "fieldw_blind":
            score = w * (1.0 - a)
        else:
            score = rng.random(N)
        idx = np.argsort(-score, kind="stable")[:k]
        succ = u_succ[t, idx] < p_cur[idx]
        a[idx[succ]] = 1.0
        last_obs[idx[succ]] = t
        a *= d
        util_sum += float(w @ a / w.sum())
    return {"util_mean": util_sum / Tn, "staleness_mean": 1.0 - util_sum / Tn}


def main():
    rows, n = [], 0
    for N in s3.NS:
        for sigma in s3.SIGMAS:
            for seed in s3.SEEDS:
                rng = np.random.default_rng(seed * 7919 + N)
                H, w, ch, p_tab, u_succ = make_het(seed, N, sigma, rng)
                for beta in BETAS:
                    for pol in POLICIES:
                        res = run_policy(pol, H, w, p_tab, u_succ, beta)
                        row = {"N": N, "sigma": sigma, "seed": seed, "beta": beta,
                               "tier": "het", "policy": pol, "T": 5000,
                               "chan": "fitge_r3_het"}
                        row.update(res)
                        rows.append(row)
                        n += 1
                print(f"[r3arm2] N={N} sigma={sigma} seed={seed} done ({n})", flush=True)
    with open("results_real/runs_r3_arm2.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[r3arm2] WROTE results_real/runs_r3_arm2.jsonl rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
