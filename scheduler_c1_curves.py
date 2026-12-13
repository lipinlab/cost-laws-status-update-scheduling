#!/usr/bin/env python3
"""scheduler_c1_curves.py -- C1: learning curves + hyperparameter scan (PREREG_C_20261212).

Six DQN configs, budget 20000 x 500 = 1e7 steps, checkpoint val curves at
{2e5, 1e6, 5e6, 1e7}. Phase B: best arm on the reference cell, n=10 paired vs
composed. Imports scheduler_v3_drl and scheduler_v3 via __file__ (L09).
Usage: python3 scheduler_c1_curves.py --arm <0-5> | --phase b
"""
import argparse
import importlib.util
import json
import os
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


drl = _load("sched_drl_c1", "scheduler_v3_drl.py")
v3 = _load("sched_v3_c1", "scheduler_v3.py")

QNet = drl.QNet
feats = drl.feats
eval_loop = drl.eval_loop
net_scorer = drl.net_scorer
val_mean_util = drl.val_mean_util
make_world = v3.make_world
make_tables = v3.make_tables

EP_LEN = 500
EPISODES = 20000
CKPT_EPS = (400, 2000, 10000, 20000)
VAL_T = 5000
OUT = os.path.join(HERE, "results_c1")

GRID = [
    ((64, 64), 1e-3, "dqn64_lr1e3"),
    ((64, 64), 3e-4, "dqn64_lr3e4"),
    ((64, 64), 3e-5, "dqn64_lr3e5"),
    ((128, 128), 1e-3, "dqn128_lr1e3"),
    ((128, 128), 3e-4, "dqn128_lr3e4"),
    ((128, 128), 3e-5, "dqn128_lr3e5"),
]


def composed_fn(a, age, w, p_cur, d):
    return w * (1.0 - a) * p_cur


def train_curve(hidden, lr, device, ckpt_eps, seed_base):
    torch.manual_seed(seed_base)
    rng = np.random.default_rng(seed_base)
    net = QNet(hidden, False).to(device)
    tgt = QNet(hidden, False).to(device)
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = torch.nn.functional.huber_loss
    buf = []
    grad_steps = 0
    curves = {}
    t0 = time.time()
    for ep in range(EPISODES):
        sigma = float(rng.choice(v3.SIGMAS))
        N = int(rng.choice(v3.NS))
        ep_seed = int(rng.integers(1, 2 ** 31 - 1))
        H, w = make_world(ep_seed, N, sigma)
        ch, u_succ = make_tables(ep_seed, N, EP_LEN)
        tier = "t1" if rng.random() < 0.5 else "t2"
        beta = 0.1 if rng.random() < 0.5 else 0.2
        p_g, p_b = v3.TIERS[tier]
        p_tab = np.where(ch == 1, p_g, p_b)
        d = 0.5 ** (1.0 / H)
        a = np.ones(N)
        last_obs = np.zeros(N, dtype=np.int64)
        k = max(1, int(np.ceil(N * beta)))
        eps = max(0.05, 1.0 - 0.95 * ep / 1000.0)
        for t in range(EP_LEN):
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
            p_next = p_tab[t + 1] if t + 1 < EP_LEN else p_cur
            age2 = ((t + 1) - last_obs).astype(np.float64)
            F2 = feats(a, age2, w, p_next, d)
            with torch.no_grad():
                q2 = tgt(torch.from_numpy(F2).to(device)).cpu().numpy()
                top2 = np.argsort(-q2, kind="stable")[:k]
                v_next = float(q2[top2].mean())
            y = r if t == EP_LEN - 1 else r + drl.GAMMA * v_next
            j = int(idx[int(rng.integers(len(idx)))])
            buf.append((F[j], y))
            if len(buf) > drl.BUFFER_CAP:
                buf = buf[-(drl.BUFFER_CAP // 2):]
            if (t + 1) % drl.GRAD_EVERY == 0 and len(buf) >= drl.BATCH:
                bi = rng.integers(0, len(buf), drl.BATCH)
                xs = torch.from_numpy(np.stack([buf[i][0] for i in bi])).to(device)
                ys = torch.tensor([buf[i][1] for i in bi],
                                  dtype=torch.float32, device=device)
                loss = loss_fn(net(xs), ys)
                opt.zero_grad()
                loss.backward()
                opt.step()
                grad_steps += 1
                if grad_steps % drl.TARGET_SYNC == 0:
                    tgt.load_state_dict(net.state_dict())
        if (ep + 1) in ckpt_eps:
            v = val_mean_util(net, device, drl.VAL_SEEDS, VAL_T)
            curves[(ep + 1) * EP_LEN] = v
            print("ckpt steps=%d val_util=%.6f" % ((ep + 1) * EP_LEN, v), flush=True)
    return net, time.time() - t0, curves


def run_arm(i):
    hidden, lr, name = GRID[i]
    device = torch.device("cpu")
    torch.set_num_threads(4)
    seed_base = 777 + i
    net, wall, curves = train_curve(hidden, lr, device, CKPT_EPS, seed_base)
    torch.save(net.state_dict(), os.path.join(OUT, "net_%s.pt" % name))
    rec = {"arm": name, "hidden": list(hidden), "lr": lr, "seed_base": seed_base,
           "wall_s": round(wall, 1), "curves": {str(k): v for k, v in curves.items()}}
    with open(os.path.join(OUT, "curve_%s.json" % name), "w") as f:
        json.dump(rec, f, indent=1)
    print("ARM DONE %s wall=%.0fs" % (name, wall), flush=True)


def phase_b():
    recs = [json.load(open(os.path.join(OUT, "curve_%s.json" % n)))
            for _, _, n in GRID]
    best = max(recs, key=lambda r: list(r["curves"].values())[-1])
    name = best["arm"]
    hidden = tuple(best["hidden"])
    net = QNet(hidden, False)
    net.load_state_dict(torch.load(os.path.join(OUT, "net_%s.pt" % name)))
    net.eval()
    fn = net_scorer(net, torch.device("cpu"))
    seeds = list(range(2026121200, 2026121210))
    rows = []
    for seed in seeds:
        H, w = make_world(seed, 50, 0.9)
        ch, u_succ = make_tables(seed, 50, VAL_T)
        for tag, f in (("learner", fn), ("composed", composed_fn)):
            res = eval_loop(f, H, w, ch, u_succ, 0.1, "t1")
            rows.append({"seed": seed, "arm": tag, "util_mean": res["util_mean"]})
    lu = [r["util_mean"] for r in rows if r["arm"] == "learner"]
    cu = [r["util_mean"] for r in rows if r["arm"] == "composed"]
    diffs = [a - b for a, b in zip(lu, cu)]
    m = sum(diffs) / len(diffs)
    sd = (sum((x - m) ** 2 for x in diffs) / (len(diffs) - 1)) ** 0.5
    se = sd / (len(diffs) ** 0.5)
    def val_of(f):
        us = []
        for sd in drl.VAL_SEEDS:
            for N2 in v3.NS:
                for sg in v3.SIGMAS:
                    H2, w2 = make_world(sd, N2, sg)
                    ch2, us2 = make_tables(sd, N2, VAL_T)
                    for b2 in v3.BETAS:
                        for tr in v3.TIERS:
                            us.append(eval_loop(f, H2, w2, ch2, us2, b2, tr)["util_mean"])
        return float(np.mean(us))
    comp_val = val_of(composed_fn)
    learner_val = val_of(fn)
    with open(os.path.join(OUT, "phaseb_reference_cell.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + chr(10))
    vtxt = ["verdict_c1 (PREREG_C_20261212)",
            "best arm: %s (final val %.6f)" % (name, list(best["curves"].values())[-1]),
            "composed val on same grid: %.6f" % comp_val,
            "learner val on same grid: %.6f" % learner_val,
            "H-C1a verdict: %s" % ("SUPPORTED (learner does not beat composed at 1e7 steps)" if learner_val < comp_val else "REVERSED (learner beats composed on the val grid -- report to user)"),
            "reference cell (N=50 sigma=0.9 beta=0.1 t1, n=10 paired):",
            "learner-composed util diff mean=%.6f CI95=[%.6f,%.6f]" % (m, m - 1.96 * se, m + 1.96 * se),
            "H-C1a: learner beats composed at any checkpoint/cell? -> see curves + phaseb (report honestly)"]
    with open(os.path.join(OUT, "verdict_c1.txt"), "w") as f:
        f.write(chr(10).join(vtxt) + chr(10))
    print(chr(10).join(vtxt), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=int, default=-1)
    ap.add_argument("--phase", default="")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.phase == "b":
        phase_b()
    else:
        run_arm(a.arm)
