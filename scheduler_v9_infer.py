#!/usr/bin/env python3
"""v9: belief-state channel inference arms (PREREG_20261124_infer.md).

Policy sees ONLY its own attempts' outcomes (ACK/NAK analogue); the two-state
channel is hidden. Score uses p_hat = E[success prob | belief] in place of the
oracle p_cur. Oracle/blind arms route through scheduler_v3.run_policy unchanged
(bitwise regression gate against v8). Environment tables reuse
scheduler_v8_realchannel.make_tables_real (same generation code path).
"""
import argparse
import json
import os

import numpy as np

import scheduler_v3 as s3
import scheduler_v8_realchannel as v8

POLICIES = ("aoi_blind", "fieldw_ca", "fieldw_hmm", "fieldw_hmm_mis",
            "fieldw_emd", "fieldw_emd_ema")
INFER = ("fieldw_hmm", "fieldw_hmm_mis", "fieldw_emd", "fieldw_emd_ema")
EMD_LAMBDA = 0.95  # fixed a priori (PREREG); memory ~20 ticks


def run_policy_infer(policy, H, w, ch, u_succ, beta, tier, p_gb, p_bg):
    Tn, N = u_succ.shape
    p_g, p_b = s3.TIERS[tier]
    p_tab = np.where(ch == 1, p_g, p_b)  # environment truth; policy never reads
    d = 0.5 ** (1.0 / H)
    a = np.ones(N)
    last_obs = np.zeros(N, dtype=np.int64)
    k = max(1, int(np.ceil(N * beta)))
    thr = 2 * H.astype(np.int64)
    below_run = np.zeros(N, dtype=np.int64)
    util_sum = tstar_sum = brier_sum = 0.0
    starvation = starve_events = refreshes = 0

    if policy == "fieldw_hmm_mis":
        pg, pb = min(1.0, p_gb * 2.0), p_bg * 0.5
    else:
        pg, pb = p_gb, p_bg
    b = np.full(N, pg / (pg + pb))
    al = np.ones(N)
    be = np.ones(N)
    p_ema = np.full(N, 0.5)

    for t in range(Tn):
        age = (t - last_obs).astype(np.float64)
        if policy == "fieldw_emd":
            p_hat = al / (al + be)
        elif policy == "fieldw_emd_ema":
            p_hat = p_ema
        else:
            p_hat = (1.0 - b) * p_g + b * p_b
        score = w * (1.0 - a) * p_hat
        idx = np.argsort(-score, kind="stable")[:k]
        succ = u_succ[t, idx] < p_tab[t, idx]
        done = idx[succ]
        a[done] = 1.0
        last_obs[done] = t
        refreshes += len(idx)
        a *= d
        util_sum += float(w @ a / w.sum())
        tstar_sum += 1.0 - float(a.mean())
        below_run = np.where(a < s3.THETA, below_run + 1, 0)
        starve_events += int((below_run == thr).sum())
        starvation += int((a < s3.THETA).sum())
        brier_sum += float(np.mean((p_hat - p_tab[t]) ** 2))
        if policy == "fieldw_emd":
            al *= EMD_LAMBDA
            be *= EMD_LAMBDA
            al[idx] += succ.astype(np.float64)
            be[idx] += (~succ).astype(np.float64)
        elif policy == "fieldw_emd_ema":
            p_ema[idx] = EMD_LAMBDA * p_ema[idx] + (1.0 - EMD_LAMBDA) * succ.astype(np.float64)
        else:
            lik_b = np.where(succ, p_b, 1.0 - p_b)
            lik_g = np.where(succ, p_g, 1.0 - p_g)
            den = b[idx] * lik_b + (1.0 - b[idx]) * lik_g + 1e-300
            b[idx] = b[idx] * lik_b / den
            b = pg * (1.0 - b) + (1.0 - pb) * b

    return {"util_mean": util_sum / Tn, "staleness_mean": 1.0 - util_sum / Tn,
            "tstar_mean": tstar_sum / Tn, "tstar_end": 1.0 - float(a.mean()),
            "starve_frac": starvation / (Tn * N), "starve_events": starve_events,
            "refreshes": refreshes, "brier": brier_sum / Tn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="fitge", choices=["synthetic", "fitge"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results_infer")
    ap.add_argument("--seeds", type=int, default=len(s3.SEEDS))
    ap.add_argument("--horizon", type=int, default=5000)
    ap.add_argument("--p_gb", type=float, default=None)
    ap.add_argument("--p_bg", type=float, default=None)
    args = ap.parse_args()
    p_over = (args.p_gb, args.p_bg) if args.p_gb and args.p_bg else None
    os.makedirs(args.out, exist_ok=True)

    rows, n = [], 0
    for N in s3.NS:
        for sigma in s3.SIGMAS:
            for seed in s3.SEEDS[: args.seeds]:
                H, w = s3.make_world(seed, N, sigma)
                ch, u_succ = v8.make_tables_real(seed, N, args.horizon,
                                                 args.mode, None, p_over)
                for beta in s3.BETAS:
                    for tier in s3.TIERS:
                        for pol in POLICIES:
                            if pol in ("aoi_blind", "fieldw_ca"):
                                res = s3.run_policy(pol, H, w, ch, u_succ, beta, tier)
                                res["brier"] = 0.0 if pol == "fieldw_ca" else -1.0
                            else:
                                res = run_policy_infer(pol, H, w, ch, u_succ,
                                                       beta, tier,
                                                       p_over[0] if p_over else 0.1,
                                                       p_over[1] if p_over else 0.2)
                            row = {"N": N, "sigma": sigma, "seed": seed,
                                   "beta": beta, "tier": tier, "policy": pol,
                                   "T": args.horizon, "chan": args.tag}
                            row.update(res)
                            rows.append(row)
                            n += 1
                print(f"[v9:{args.tag}] N={N} sigma={sigma} seed={seed} done ({n})",
                      flush=True)

    jl = os.path.join(args.out, f"runs_v9_{args.tag}.jsonl")
    with open(jl, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[v9:{args.tag}] WROTE {jl} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
