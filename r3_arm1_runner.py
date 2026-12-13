#!/usr/bin/env python3
"""R3 Arm 1 (PREREG_20261123_realtrace.md): rerun main grid with the blind-fitted
tier (severity + transitions), betas {0.1, 0.2} per frozen spec."""
import json
import statistics as st

import numpy as np

import scheduler_v3 as s3
import scheduler_v8_realchannel as v8

FITS = json.load(open("data_mawi/ge_fit_blind_20261125.json"))
P_GB = st.median(f["p_gb"] for f in FITS)
P_BG = st.median(f["p_bg"] for f in FITS)
S_G = st.median(1 - f["e0"] for f in FITS)
S_B = st.median(1 - f["e1"] for f in FITS)
s3.TIERS["t_real"] = (S_G, S_B)
BETAS = (0.1, 0.2)
POLICIES = ("aoi_blind", "aoi_ca", "waoi_ca", "fieldw_ca", "fieldw_blind", "random")


def main():
    print(f"[r3arm1] fitted tier: transitions {P_GB:.5f}/{P_BG:.5f} severity {S_G:.5f}/{S_B:.5f}",
          flush=True)
    rows, n = [], 0
    for N in s3.NS:
        for sigma in s3.SIGMAS:
            for seed in s3.SEEDS:
                H, w = s3.make_world(seed, N, sigma)
                ch, u_succ = v8.make_tables_real(seed, N, 5000, "fitge", None, (P_GB, P_BG))
                for beta in BETAS:
                    for pol in POLICIES:
                        res = s3.run_policy(pol, H, w, ch, u_succ, beta, "t_real")
                        row = {"N": N, "sigma": sigma, "seed": seed, "beta": beta,
                               "tier": "t_real", "policy": pol, "T": 5000,
                               "chan": "fitge_r3"}
                        row.update(res)
                        rows.append(row)
                        n += 1
                print(f"[r3arm1] N={N} sigma={sigma} seed={seed} done ({n})", flush=True)
    with open("results_real/runs_r3_arm1.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[r3arm1] WROTE results_real/runs_r3_arm1.jsonl rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
