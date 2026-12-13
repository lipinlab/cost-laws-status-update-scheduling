#!/usr/bin/env python3
"""scheduler_v8_realchannel -- real-trace burst-structure channel variants.
AMENDMENT 1: load-coupled burst structure from Abilene TM.
Only the channel STATE trajectory (burst structure) is swapped; per-state success
probabilities (s3.TIERS), policies, scoring and all other factors stay identical.
Modes:
  synthetic  -- delegate to s3.make_tables (bitwise parity gate vs v3)
  fitge      -- geometric GE, pooled-median fitted transitions (arm 1)
  fitdist    -- per-source transitions sampled from 144 OD fits (arm 2)
  empirical  -- semi-Markov, regime dwells resampled from empirical OD runs (tail-preserving)
"""
import argparse, gzip, json, os
import numpy as np
import scheduler_v3 as s3

OD_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_real", "X01.gz")


def load_od(weeks=1):
    base = os.path.dirname(OD_PATH)
    parts = []
    for w in range(1, weeks + 1):
        rows = np.loadtxt(gzip.open(os.path.join(base, f"X{w:02d}.gz"), "rt"))
        parts.append(rows[:, :144])
    return np.vstack(parts)


def fit_regimes(dem):
    fits = []
    for j in range(dem.shape[1]):
        x = dem[:, j]
        hi = (x > np.median(x)).astype(np.int8)
        d = np.diff(np.concatenate(([0], hi, [0])))
        ons = np.where(d == 1)[0]
        offs = np.where(d == -1)[0]
        odw = offs - ons
        fdw = ons[1:] - offs[:-1]
        if len(odw) > 1 and len(fdw) > 1:
            fits.append({"p_gb": 1.0 / odw.mean(), "p_bg": 1.0 / fdw.mean(),
                         "on": odw, "off": fdw})
    return fits


def make_tables_real(seed, N, T, mode, fits, p_over=None):
    if mode == "synthetic":
        return s3.make_tables(seed, N, T)
    rng = np.random.default_rng(seed * 1000 + N + 7)
    ch = np.zeros((T, N), dtype=np.uint8)
    if mode == "fitge":
        if p_over:
            pg = np.full(N, float(p_over[0]))
            pb = np.full(N, float(p_over[1]))
        else:
            pg = np.full(N, float(np.median([f["p_gb"] for f in fits])))
            pb = np.full(N, float(np.median([f["p_bg"] for f in fits])))
        ch[0] = (rng.random(N) < pb / (pb + pg)).astype(np.uint8)
        for t in range(1, T):
            u = rng.random(N)
            prev = ch[t - 1]
            ch[t] = np.where(prev == 1, (u >= pg).astype(np.uint8),
                             (u < pb).astype(np.uint8))
    elif mode in ("fitdist", "empirical"):
        picks = [fits[int(rng.integers(len(fits)))] for _ in range(N)]
        if mode == "fitdist":
            pg = np.array([p["p_gb"] for p in picks])
            pb = np.array([p["p_bg"] for p in picks])
            ch[0] = (rng.random(N) < pb / (pb + pg)).astype(np.uint8)
            for t in range(1, T):
                u = rng.random(N)
                prev = ch[t - 1]
                ch[t] = np.where(prev == 1, (u >= pg).astype(np.uint8),
                                 (u < pb).astype(np.uint8))
        else:
            for i, p in enumerate(picks):
                state = int(rng.random() < 0.5)
                t = 0
                while t < T:
                    dwells = p["on"] if state == 1 else p["off"]
                    L = max(1, min(int(dwells[rng.integers(len(dwells))]), T - t))
                    ch[t:t + L, i] = state
                    t += L
                    state = 1 - state
    else:
        raise SystemExit(f"unknown mode {mode}")
    u_succ = rng.random((T, N))
    return ch, u_succ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="fitge",
                    choices=["synthetic", "fitge", "fitdist", "empirical"])
    ap.add_argument("--out", default="results_real/runs_v8")
    ap.add_argument("--seeds", type=int, default=len(s3.SEEDS))
    ap.add_argument("--horizon", type=int, default=5000)
    ap.add_argument("--weeks", type=int, default=1)
    ap.add_argument("--p_gb", type=float, default=None)
    ap.add_argument("--p_bg", type=float, default=None)
    args = ap.parse_args()
    p_over = (args.p_gb, args.p_bg) if args.p_gb and args.p_bg else None
    os.makedirs(args.out, exist_ok=True)

    fits = None
    fits = None
    if args.mode != "synthetic" and not p_over:
        fits = fit_regimes(load_od(args.weeks))
        print(f"[v8] fitted {len(fits)} OD regime profiles from {OD_PATH}", flush=True)

    rows, n = [], 0
    for N in s3.NS:
        for sigma in s3.SIGMAS:
            for seed in s3.SEEDS[: args.seeds]:
                H, w = s3.make_world(seed, N, sigma)
                ch, u_succ = make_tables_real(seed, N, args.horizon, args.mode, fits, p_over)
                for beta in s3.BETAS:
                    for tier in s3.TIERS:
                        for pol in s3.POLICIES:
                            res = s3.run_policy(pol, H, w, ch, u_succ, beta, tier)
                            row = {"N": N, "sigma": sigma, "seed": seed,
                                   "beta": beta, "tier": tier, "policy": pol,
                                   "T": args.horizon, "chan": args.mode + ("_pkt" if p_over else "")}
                            row.update(res)
                            rows.append(row)
                            n += 1
                print(f"[v8:{args.mode}] N={N} sigma={sigma} seed={seed} done ({n})", flush=True)

    jl = os.path.join(args.out, f"scheduler_v8_{args.mode}{'_pkt' if p_over else ''}.jsonl")
    with open(jl, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"OK: {n} runs -> {jl}", flush=True)


if __name__ == "__main__":
    main()
