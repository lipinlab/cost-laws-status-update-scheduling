#!/usr/bin/env python3
"""scheduler_v3.py — Experiment 2V3: field-state scheduling on Gilbert-Elliott
bursty channels, with heterogeneity scan (per PREREG_20261007.md + pre-run amendments).

World: N sources; activity a_i decays a_i *= d_i (d_i = 0.5^(1/H_i), H_i ~ lognormal
sigma clipped [50, 2000], mean 425); successful observation resets a_i = 1.
Channel (per source, shared across policies): 2-state Gilbert-Elliott, good run
mean 10 steps (p->b = 0.1), bad run mean 5 steps (b->g = 0.2).  Two quality tiers:
  t1: p_good=0.95, p_bad=0.25   (mean-coupled)
  t2: p_good=0.70, p_bad=0.15   (weak-good)
Success iff u[t,i] < p_state; u[t,i]~U(0,1) and the state table are shared by all
policies (paired design); tiers share the same state trajectory and u table.

Policies (score = priority, top-k observed per step):
  aoi_blind   age_i
  aoi_ca      age_i * p_cur_i
  waoi_ca     w_i * age_i * p_cur_i          (strong baseline)
  fieldw_ca   w_i * (1 - a_i) * p_cur_i      (the claim)
  fieldw_blind w_i * (1 - a_i)               (CSI ablation)
  random      uniform

Task weights: Zipf(1.2) shuffled per seed (main grid; see amendment 1).
Sanity tier (fail-fast at startup, w uniform, blind arms only): sigma=0 =>
fieldw_blind and aoi_blind trajectories bit-identical.

Usage: python3 scheduler_v3.py --out results_v3 [--seeds N] [--horizon T]
"""

import argparse
import json
import os

import numpy as np

SEEDS = list(range(2026100700, 2026100730))
NS = [50, 200]
SIGMAS = [0.0, 0.3, 0.6, 0.9]
BETAS = [0.1, 0.2]
TIERS = {"t1": (0.95, 0.25), "t2": (0.70, 0.15)}
POLICIES = ("aoi_blind", "aoi_ca", "waoi_ca", "fieldw_ca", "fieldw_blind", "random")
H_MEAN, H_CLIP = 425.0, (50.0, 2000.0)
P_GB, P_BG = 0.1, 0.2          # good->bad, bad->good (mean runs 10 / 5 steps)
THETA = 0.05


def make_world(seed, N, sigma):
    rng = np.random.default_rng(seed * 1000 + N)
    if sigma > 0:
        mu = np.log(H_MEAN) - 0.5 * sigma ** 2
        H = np.clip(rng.lognormal(mu, sigma, N), *H_CLIP)
    else:
        H = np.full(N, H_MEAN)
    ranks = np.arange(1, N + 1, dtype=np.float64)
    w = ranks ** (-1.2)
    rng.shuffle(w)
    return H, w


def make_tables(seed, N, T):
    """Shared GE state trajectory + success uniforms (paired across policies)."""
    rng = np.random.default_rng(seed * 1000 + N + 7)
    ch = np.zeros((T, N), dtype=np.uint8)          # 0=bad, 1=good
    ch[0] = (rng.random(N) < P_BG / (P_BG + P_GB)).astype(np.uint8)
    for t in range(1, T):
        u = rng.random(N)
        prev = ch[t - 1]
        ch[t] = np.where(prev == 1,
                         (u >= P_GB).astype(np.uint8),   # stay good w.p. 0.9
                         (u < P_BG).astype(np.uint8))    # leave bad w.p. 0.2
    u_succ = rng.random((T, N))
    return ch, u_succ


def run_policy(policy, H, w, ch, u_succ, beta, tier):
    Tn, N = u_succ.shape
    p_g, p_b = TIERS[tier]
    p_tab = np.where(ch == 1, p_g, p_b)            # (T,N) success prob
    d = 0.5 ** (1.0 / H)
    a = np.ones(N)
    last_obs = np.zeros(N, dtype=np.int64)
    k = max(1, int(np.ceil(N * beta)))
    rng = np.random.default_rng(12345 + N + (0 if policy != "random" else 1))

    util_sum = tstar_sum = 0.0
    starvation = starve_events = refreshes = 0
    below_run = np.zeros(N, dtype=np.int64)
    thr = 2 * H.astype(np.int64)

    for t in range(Tn):
        age = (t - last_obs).astype(np.float64)
        p_cur = p_tab[t]
        if policy == "aoi_blind":
            score = age
        elif policy == "aoi_ca":
            score = age * p_cur
        elif policy == "waoi_ca":
            score = w * age * p_cur
        elif policy == "fieldw_ca":
            score = w * (1.0 - a) * p_cur
        elif policy == "fieldw_blind":
            score = w * (1.0 - a)
        else:
            score = rng.random(N)
        idx = np.argsort(-score, kind="stable")[:k]
        succ = u_succ[t, idx] < p_cur[idx]
        done = idx[succ]
        a[done] = 1.0
        last_obs[done] = t
        refreshes += len(idx)
        a *= d
        util_sum += float(w @ a / w.sum())
        tstar_sum += 1.0 - float(a.mean())
        below_run = np.where(a < THETA, below_run + 1, 0)
        starve_events += int((below_run == thr).sum())
        starvation += int((a < THETA).sum())

    return {"util_mean": util_sum / Tn, "staleness_mean": 1.0 - util_sum / Tn,
            "tstar_mean": tstar_sum / Tn, "tstar_end": 1.0 - float(a.mean()),
            "starve_frac": starvation / (Tn * N), "starve_events": starve_events,
            "refreshes": refreshes}


def sanity_check(T):
    """sigma=0, w uniform, blind arms => bit-identical trajectories."""
    for seed in SEEDS:
        N = 50
        H, _ = make_world(seed, N, 0.0)
        w = np.ones(N)
        ch, u_succ = make_tables(seed, N, T)
        ra = run_policy("aoi_blind", H, w, ch, u_succ, 0.1, "t1")
        rf = run_policy("fieldw_blind", H, w, ch, u_succ, 0.1, "t1")
        if ra["util_mean"] != rf["util_mean"]:
            raise SystemExit(f"FAIL sanity: sigma=0 blind arms diverge seed={seed}: "
                             f"{ra['util_mean']} vs {rf['util_mean']}")
    print(f"[sanity] OK: fieldw_blind == aoi_blind bitwise over {len(SEEDS)} seeds "
          f"(sigma=0, w uniform, blind arms).", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_v3")
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--horizon", type=int, default=5000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sanity_check(args.horizon)

    rows, n = [], 0
    for N in NS:
        for sigma in SIGMAS:
            for seed in SEEDS[: args.seeds]:
                H, w = make_world(seed, N, sigma)
                ch, u_succ = make_tables(seed, N, args.horizon)
                for beta in BETAS:
                    for tier in TIERS:
                        for pol in POLICIES:
                            res = run_policy(pol, H, w, ch, u_succ, beta, tier)
                            row = {"N": N, "sigma": sigma, "seed": seed,
                                   "beta": beta, "tier": tier, "policy": pol,
                                   "T": args.horizon}
                            row.update(res)
                            rows.append(row)
                            n += 1
                print(f"[scheduler_v3] N={N} sigma={sigma} seed={seed} done ({n})",
                      flush=True)

    jl = os.path.join(args.out, "scheduler_v3.jsonl")
    with open(jl, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"OK: {n} runs -> {jl}", flush=True)


if __name__ == "__main__":
    main()
