#!/usr/bin/env python3
"""scheduler_c2_imitation.py -- C2a: imitation warm-start + DQN fine-tune (PREREG_C_20261212).

BC-pretrains the scorer on the composed score (starts AT composed level), then
fine-tunes with the C1 training loop (same budget/checkpoints). Arms = the two
best C1 configs. Usage: python3 scheduler_c2_imitation.py --arm <0-1>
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


drl = _load("sched_drl_c2", "scheduler_v3_drl.py")
v3 = _load("sched_v3_c2", "scheduler_v3.py")
c1 = _load("sched_c1_c2", "scheduler_c1_curves.py")

QNet = drl.QNet
feats = drl.feats
eval_loop = drl.eval_loop
net_scorer = drl.net_scorer
make_world = v3.make_world
make_tables = v3.make_tables
EP_LEN = 500
EPISODES = 20000
CKPT_EPS = (400, 2000, 10000, 20000)
VAL_T = 5000
OUT = os.path.join(HERE, "results_c2")
GRID = [((64, 64), 3e-5, "c2a_64_lr3e5"), ((64, 64), 3e-4, "c2a_64_lr3e4")]


def composed_fn(a, age, w, p_cur, d):
    return w * (1.0 - a) * p_cur


def bc_pretrain(hidden, device, n_states=20000, epochs=40, seed=555):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = QNet(hidden, False).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    xs, ys = [], []

    def add_block(Fs, ts):
        ta = np.asarray(ts, dtype=np.float64)
        z = (ta - ta.mean()) / (ta.std() + 1e-9)
        xs.extend(Fs)
        ys.extend([float(v) for v in z])

    while len(xs) < n_states:
        N = int(rng.choice(v3.NS))
        ep_seed = int(rng.integers(1, 2 ** 31 - 1))
        H, w = make_world(ep_seed, N, float(rng.choice(v3.SIGMAS)))
        ch, u_succ = make_tables(ep_seed, N, VAL_T)
        p_g, p_b = v3.TIERS["t1" if rng.random() < 0.5 else "t2"]
        p_tab = np.where(ch == 1, p_g, p_b)
        d = 0.5 ** (1.0 / H)
        a = np.ones(N)
        last_obs = np.zeros(N, dtype=np.int64)
        for t in range(VAL_T):
            age = (t - last_obs).astype(np.float64)
            if t % 25 == 0:
                F = feats(a, age, w, p_tab[t], d)
                tgt = composed_fn(a, age, w, p_tab[t], d)
                add_block([F[i] for i in range(N)], [float(tgt[i]) for i in range(N)])
            k = max(1, int(np.ceil(N * 0.1)))
            idx = np.argsort(-(w * (1.0 - a) * p_tab[t]), kind="stable")[:k]
            succ = u_succ[t, idx] < p_tab[t, idx]
            done = idx[succ]
            a[done] = 1.0
            last_obs[done] = t
            a *= d
    p_pool = [0.95, 0.25, 0.7, 0.15]
    for _ in range(n_states // 2):
        N = int(rng.choice(v3.NS))
        ep_seed = int(rng.integers(1, 2 ** 31 - 1))
        H, w = make_world(ep_seed, N, 0.5)
        d = 0.5 ** (1.0 / H)
        a = rng.uniform(0.0, 1.0, N)
        age = rng.uniform(0.0, 5000.0, N)
        p = np.array([p_pool[int(rng.integers(4))] for _ in range(N)])
        F = feats(a, age, w, p, d)
        tgt = composed_fn(a, age, w, p, d)
        add_block([F[i] for i in range(N)], [float(tgt[i]) for i in range(N)])
    X = torch.from_numpy(np.stack(xs)).to(device)
    Y = torch.tensor(ys, dtype=torch.float32, device=device)
    n = X.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n)
        for bi in range(0, n, 512):
            idx = perm[bi:bi + 512]
            pred = net(X[idx]).squeeze(-1)
            loss = torch.nn.functional.mse_loss(pred, Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net, float(loss.detach())


def train_curve_warm(hidden, lr, device, ckpt_eps, seed_base, init_net):
    torch.manual_seed(seed_base)
    rng = np.random.default_rng(seed_base)
    net = QNet(hidden, False).to(device)
    net.load_state_dict(init_net.state_dict())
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
            v = c1.val_of_dbg(net, device) if hasattr(c1, "val_of_dbg") else None
            fn = net_scorer(net, device)
            us = []
            for sd in drl.VAL_SEEDS:
                for N2 in v3.NS:
                    for sg in v3.SIGMAS:
                        H2, w2 = make_world(sd, N2, sg)
                        ch2, us2 = make_tables(sd, N2, VAL_T)
                        for b2 in v3.BETAS:
                            for tr in v3.TIERS:
                                us.append(eval_loop(fn, H2, w2, ch2, us2, b2, tr)["util_mean"])
            curves[(ep + 1) * EP_LEN] = float(np.mean(us))
            print("ckpt steps=%d val_util=%.6f" % ((ep + 1) * EP_LEN, curves[(ep + 1) * EP_LEN]), flush=True)
    return net, time.time() - t0, curves


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    hidden, lr, name = GRID[a.arm]
    device = torch.device("cpu")
    torch.set_num_threads(4)
    net0, bc_loss = bc_pretrain(hidden, device)
    print("BC done mse=%.6f" % bc_loss, flush=True)
    fn0 = net_scorer(net0, device)
    def _val(f, seeds):
        us = []
        for sd in seeds:
            for N2 in v3.NS:
                for sg in v3.SIGMAS:
                    H2, w2 = make_world(sd, N2, sg)
                    ch2, us2 = make_tables(sd, N2, VAL_T)
                    for b2 in v3.BETAS:
                        for tr in v3.TIERS:
                            us.append(eval_loop(f, H2, w2, ch2, us2, b2, tr)["util_mean"])
        return float(np.mean(us))
    bc_val = _val(fn0, drl.VAL_SEEDS[:2])
    comp_val = _val(composed_fn, drl.VAL_SEEDS[:2])
    print("BC val=%.6f composed val=%.6f" % (bc_val, comp_val), flush=True)
    assert bc_val >= 0.95 * comp_val, "BC warm-start failed premise: %.6f vs %.6f" % (bc_val, comp_val)
    us0 = [bc_val]
    for sd in drl.VAL_SEEDS[:2]:
        for N2 in v3.NS:
            for sg in v3.SIGMAS:
                H2, w2 = make_world(sd, N2, sg)
                ch2, us2 = make_tables(sd, N2, VAL_T)
                for b2 in v3.BETAS:
                    for tr in v3.TIERS:
                        us0.append(eval_loop(fn0, H2, w2, ch2, us2, b2, tr)["util_mean"])
    print("BC val_util=%.6f (warm-start baseline)" % float(np.mean(us0)), flush=True)
    torch.save(net0.state_dict(), os.path.join(OUT, "net_%s_bc.pt" % name))
    net, wall, curves = train_curve_warm(hidden, lr, device, CKPT_EPS, 777 + a.arm, net0)
    torch.save(net.state_dict(), os.path.join(OUT, "net_%s.pt" % name))
    rec = {"arm": name, "hidden": list(hidden), "lr": lr, "bc_val": bc_val,
           "wall_s": round(wall, 1), "curves": {str(k): v for k, v in curves.items()}}
    with open(os.path.join(OUT, "curve_%s.json" % name), "w") as f:
        json.dump(rec, f, indent=1)
    print("ARM DONE %s wall=%.0fs" % (name, wall), flush=True)
