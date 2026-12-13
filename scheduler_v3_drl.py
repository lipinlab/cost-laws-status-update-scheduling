#!/usr/bin/env python3
"""scheduler_v3_drl.py -- DRL scheduling arm for Rule 2 (PREREG_20261122.md + A1-A3).

Learns the scoring function in the SAME score-then-top-k interface as the rules,
on the SAME paired tables as scheduler_v3 (imported via __file__, L09).

Phases: pairing fail-fast gates -> train grid (2x2 + linear) -> validation ->
frozen eval on the scheduler_v3 grid. Usage: python3 scheduler_v3_drl.py --out results_v3 [--quick]
"""

import argparse
import importlib.util
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "sched_v3", os.path.join(HERE, "scheduler_v3.py"))
sched_v3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sched_v3)

make_world = sched_v3.make_world
make_tables = sched_v3.make_tables
run_policy = sched_v3.run_policy

NS = sched_v3.NS
SIGMAS = sched_v3.SIGMAS
TIERS = sched_v3.TIERS
BETAS = sched_v3.BETAS
THETA = sched_v3.THETA
SEEDS = sched_v3.SEEDS

VAL_SEEDS = list(range(2026112200, 2026112208))
GAMMA = 0.99
BUFFER_CAP = 100_000
BATCH = 256
GRAD_EVERY = 4
TARGET_SYNC = 200
EPISODES = 2000
EP_LEN = 500
H_CLIP = 2000.0

torch.set_num_threads(2)


class QNet(nn.Module):
    def __init__(self, hidden, linear=False):
        super().__init__()
        self.linear = linear
        if linear:
            self.net = nn.Linear(5, 1)
        else:
            layers, din = [], 5
            for h in hidden:
                layers += [nn.Linear(din, h), nn.ReLU()]
                din = h
            layers += [nn.Linear(din, 1)]
            self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def feats(a, age, w, p_cur, d):
    F = np.empty((a.shape[0], 5), dtype=np.float32)
    F[:, 0] = a
    F[:, 1] = np.minimum(age / H_CLIP, 3.0)
    F[:, 2] = w
    F[:, 3] = p_cur
    F[:, 4] = d
    return F


def eval_loop(score_fn, H, w, ch, u_succ, beta, tier):
    """Accounting identical to run_policy (by construction + bitwise gates below)."""
    Tn, N = u_succ.shape
    p_g, p_b = TIERS[tier]
    p_tab = np.where(ch == 1, p_g, p_b)
    d = 0.5 ** (1.0 / H)
    a = np.ones(N)
    last_obs = np.zeros(N, dtype=np.int64)
    k = max(1, int(np.ceil(N * beta)))

    util_sum = tstar_sum = 0.0
    starvation = starve_events = refreshes = 0
    below_run = np.zeros(N, dtype=np.int64)
    thr = 2 * H.astype(np.int64)

    for t in range(Tn):
        age = (t - last_obs).astype(np.float64)
        p_cur = p_tab[t]
        score = score_fn(a, age, w, p_cur, d)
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


def net_scorer(net, device):
    def fn(a, age, w, p_cur, d):
        F = feats(a, age, w, p_cur, d)
        with torch.no_grad():
            q = net(torch.from_numpy(F).to(device)).cpu().numpy()
        return q
    return fn


def pairing_gates(out_dir):
    """Fail-fast: shared tables + identical accounting. Must pass before eval."""
    jl = os.path.join(out_dir, "scheduler_v3.jsonl")
    rows = [json.loads(l) for l in open(jl)]
    row = next(r for r in rows if r["N"] == 50 and r["sigma"] == 0.0
               and r["seed"] == 2026100700 and r["beta"] == 0.1
               and r["tier"] == "t1" and r["policy"] == "aoi_blind")
    H, w = make_world(2026100700, 50, 0.0)
    ch, u_succ = make_tables(2026100700, 50, row["T"])
    res = run_policy("aoi_blind", H, w, ch, u_succ, 0.1, "t1")
    assert res["util_mean"] == row["util_mean"], (
        f"GATE1 FAIL: rerun vs jsonl {res['util_mean']} != {row['util_mean']}")

    H, w = make_world(2026100701, 200, 0.6)
    ch, u_succ = make_tables(2026100701, 200, 5000)
    for name, fn in (
            ("aoi_blind", lambda a, age, w, p, d: age),
            ("fieldw_ca", lambda a, age, w, p, d: w * (1.0 - a) * p)):
        r_ref = run_policy(name, H, w, ch, u_succ, 0.1, "t1")
        r_new = eval_loop(fn, H, w, ch, u_succ, 0.1, "t1")
        assert r_new["util_mean"] == r_ref["util_mean"], (
            f"GATE2 FAIL {name}: {r_new['util_mean']} != {r_ref['util_mean']}")
    print("[gates] OK: jsonl reproduction + eval_loop accounting bitwise", flush=True)


def train_arm(hidden, linear, lr, device, episodes, ep_len, seed_base):
    torch.manual_seed(seed_base)
    rng = np.random.default_rng(seed_base)
    net = QNet(hidden, linear).to(device)
    tgt = QNet(hidden, linear).to(device)
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.functional.huber_loss
    buf = []
    grad_steps = 0
    ep_rewards = []
    t0 = time.time()
    for ep in range(episodes):
        sigma = float(rng.choice(SIGMAS))
        N = int(rng.choice(NS))
        ep_seed = int(rng.integers(1, 2 ** 31 - 1))
        H, w = make_world(ep_seed, N, sigma)
        ch, u_succ = make_tables(ep_seed, N, ep_len)
        tier = "t1" if rng.random() < 0.5 else "t2"
        beta = 0.1 if rng.random() < 0.5 else 0.2
        p_g, p_b = TIERS[tier]
        p_tab = np.where(ch == 1, p_g, p_b)
        d = 0.5 ** (1.0 / H)
        a = np.ones(N)
        last_obs = np.zeros(N, dtype=np.int64)
        k = max(1, int(np.ceil(N * beta)))
        eps = max(0.05, 1.0 - 0.95 * ep / 1000.0)
        rsum = 0.0
        for t in range(ep_len):
            age = (t - last_obs).astype(np.float64)
            p_cur = p_tab[t]
            F = feats(a, age, w, p_cur, d)
            with torch.no_grad():
                q = net(torch.from_numpy(F).to(device)).cpu().numpy()
            scores = rng.random(N) if rng.random() < eps else q
            idx = np.argsort(-scores, kind="stable")[:k]
            succ = u_succ[t, idx] < p_cur[idx]
            done = idx[succ]
            a[done] = 1.0
            last_obs[done] = t
            a *= d
            r = float(w @ a / w.sum())
            rsum += r
            p_next = p_tab[t + 1] if t + 1 < ep_len else p_cur
            age2 = ((t + 1) - last_obs).astype(np.float64)
            F2 = feats(a, age2, w, p_next, d)
            with torch.no_grad():
                q2 = tgt(torch.from_numpy(F2).to(device)).cpu().numpy()
                top2 = np.argsort(-q2, kind="stable")[:k]
                v_next = float(q2[top2].mean())
            y = r if t == ep_len - 1 else r + GAMMA * v_next
            j = int(idx[int(rng.integers(len(idx)))])
            buf.append((F[j], y))
            if len(buf) > BUFFER_CAP:
                buf = buf[-(BUFFER_CAP // 2):]
            if (t + 1) % GRAD_EVERY == 0 and len(buf) >= BATCH:
                bi = rng.integers(0, len(buf), BATCH)
                xs = torch.from_numpy(np.stack([buf[i][0] for i in bi])).to(device)
                ys = torch.tensor([buf[i][1] for i in bi],
                                  dtype=torch.float32, device=device)
                loss = loss_fn(net(xs), ys)
                opt.zero_grad()
                loss.backward()
                opt.step()
                grad_steps += 1
                if grad_steps % TARGET_SYNC == 0:
                    tgt.load_state_dict(net.state_dict())
        ep_rewards.append(rsum / ep_len)
    wall = time.time() - t0
    return net, wall, ep_rewards


def val_mean_util(net, device, seeds, T):
    fn = net_scorer(net, device)
    us = []
    for seed in seeds:
        for N in NS:
            for sigma in SIGMAS:
                H, w = make_world(seed, N, sigma)
                ch, u_succ = make_tables(seed, N, T)
                for beta in BETAS:
                    for tier in TIERS:
                        res = eval_loop(fn, H, w, ch, u_succ, beta, tier)
                        us.append(res["util_mean"])
    return float(np.mean(us))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_v3")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    device = torch.device("cpu")

    pairing_gates(args.out)

    episodes = EPISODES
    ep_len = EP_LEN
    val_seeds = VAL_SEEDS
    val_T = 5000
    if args.quick:
        episodes, ep_len = 8, 200
        val_seeds, val_T = VAL_SEEDS[:2], 500

    grid = [( (64, 64), False, 1e-3), ((64, 64), False, 3e-4),
            ((128, 128), False, 1e-3), ((128, 128), False, 3e-4),
            ((), True, 1e-3)]
    names = ["dqn64_lr1e3", "dqn64_lr3e4", "dqn128_lr1e3", "dqn128_lr3e4",
             "linear_lr1e3"]

    train_log, val_tab, nets = {}, {}, {}
    for arm_i, ((hidden, linear, lr), nm) in enumerate(zip(grid, names)):
        # deterministic per-arm seed base (never hash(): process-salted, not reproducible)
        seed_base = 777 + arm_i
        net, wall, rew = train_arm(hidden, linear, lr, device,
                                   episodes, ep_len, seed_base=seed_base)
        v = val_mean_util(net, device, val_seeds, val_T)
        train_log[nm] = {"wall_s": round(wall, 1), "seed_base": seed_base,
                         "ep_reward_head": rew[:5], "ep_reward_tail": rew[-5:]}
        val_tab[nm] = v
        nets[nm] = net
        print(f"[train] {nm}: wall={wall:.0f}s val_util={v:.6f}", flush=True)

    dqn_best = max([n for n in names if n.startswith("dqn")], key=lambda n: val_tab[n])
    with open(os.path.join(args.out, "drl_train_log.json"), "w") as f:
        json.dump({"train": train_log, "val": val_tab,
                   "dqn_winner": dqn_best}, f, indent=1)
    print(f"[val] dqn winner: {dqn_best} ({val_tab[dqn_best]:.6f})", flush=True)

    if args.quick:
        print("QUICK done (eval skipped)", flush=True)
        return

    rows = []
    for nm, pol in ((dqn_best, "drl_dqn"), ("linear_lr1e3", "drl_linear")):
        fn = net_scorer(nets[nm], device)
        t0 = time.time()
        for N in NS:
            for sigma in SIGMAS:
                for seed in SEEDS:
                    H, w = make_world(seed, N, sigma)
                    ch, u_succ = make_tables(seed, N, 5000)
                    for beta in BETAS:
                        for tier in TIERS:
                            res = eval_loop(fn, H, w, ch, u_succ, beta, tier)
                            row = {"N": N, "sigma": sigma, "seed": seed,
                                   "beta": beta, "tier": tier, "policy": pol,
                                   "T": 5000, "arm": nm}
                            row.update(res)
                            rows.append(row)
                print(f"[eval] {pol} N={N} sigma={sigma} done ({len(rows)})",
                      flush=True)
        print(f"[eval] {pol} wall={time.time() - t0:.0f}s", flush=True)

    jl = os.path.join(args.out, "scheduler_v3_drl.jsonl")
    with open(jl, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"OK: {len(rows)} rows -> {jl}", flush=True)


if __name__ == "__main__":
    main()
