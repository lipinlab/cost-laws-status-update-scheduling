#!/usr/bin/env python3
"""
scheduler_c2b_ppo.py -- C2b: policy-gradient family arm (PREREG_C_20261212.md C2b,
2026-12-12 revision: goal = map the boundary of the claim, not paper polish).

Method chosen: PPO-lite with Plackett-Luce top-k sampling ("Gumbel-top-k")
over the SAME 5-feature score-head interface as C1 (score(a, age, w, p_cur, d),
action = top-k). REINFORCE with baseline was the fallback (preregistered
downgrade clause in PREREG_C_20261212.md C2b); PPO-lite is used here because
the clipped surrogate + learned value baseline is the more stable of the two.

Policy / value nets (shared trunk, same feats as scheduler_v3_drl):
  trunk: 5 -> 64 -> 64 -> ReLU per layer
  score head: 1 score per item; inference = deterministic top-k of scores
              (bitwise the same eval path as the DQN arms: drl.eval_loop +
               drl.net_scorer, so val is directly comparable to C1/C2a)
  value head: 1 value per item; state value V(s) = sum_i (w_i / sum w) * v_i

Objective (PPO-lite):
  Sampling: ordered top-k drawn from Plackett-Luce weights exp(score) via
  Gumbel-top-k (keys = score + Gumbel(0,1), top-k, order = draw order).
  Per step log-prob: sum_j [ score(i_j) - logsumexp over not-yet-taken items ].
  Advantage: GAE(gamma=0.99, lambda=0.95) on step reward
    r_t = (w @ a_after) / sum(w)   (step-level util, post-decay, as C1),
  with value bootstrap at the episode end; advantages normalized per episode.
  Loss = -E[ min(ratio*A, clip(ratio, 1-eps)*A) ] + 0.5 * MSE(V, GAE-return),
  ratio = exp(logp_new - logp_old), eps = 0.2; Adam; grad-norm clip 0.5.
  Episodes are the PPO rollout unit (500 steps, on-policy), 3 epochs,
  minibatch 256 steps.

Budget / protocol (identical to C1, scheduler_c1_curves.py):
  20000 episodes x 500 steps = 1e7 env steps per config; 2 configs =
  lr {3e-4, 1e-3} x hidden (64,64); checkpoints {2e5, 1e6, 5e6, 1e7} steps
  each evaluated with val_mean_util(VAL_SEEDS, T=5000) exactly as v3_drl.
  Training world sampling identical to C1 (sigma in SIGMAS, N in NS, tier and
  beta random per episode, seeded per arm, seed_base = 877 + arm index).

Pairing gates: reuses scheduler_v3_drl.pairing_gates (bitwise eval_loop vs
run_policy + jsonl reproduction) before any training; plus a selfcheck that
the numpy and torch Plackett-Luce log-probs agree.

Stabilization record (run 1 -> run 2, kept honest):
  Run 1 (identical protocol, no guards) diverged to all-NaN parameters in
  both arms between 2e5 and 1e7 steps (arm0: by 1e6; arm1: by 5e6); the NaN
  scorer degenerates to a fixed first-k policy under stable argsort, giving a
  spurious identical val 0.270126 at the later checkpoints. Run-1 artifacts are
  archived under results_c2b/run1_nan_diverged/. Run 2 adds standard PPO
  stabilizers (no protocol change, same budget/seeds/checkpoints):
  (a) log-ratio clamp exp(clamp(lp_new - lp_old, -5, 5)) against exp overflow,
  (b) logit L2 penalty 1e-3 * mean(score^2) against unbounded score logits,
  (c) fail-visible non-finite guards: non-finite loss or grads => skip step and
      count (recorded in curve json + progress lines), never silent.
  If run 2 still diverges, the preregistered downgrade is REINFORCE with
  baseline (single arm), reported as such.

Usage:
  python3 scheduler_c2b_ppo.py --arm 0|1        # one config, writes results_c2b
  python3 scheduler_c2b_ppo.py --quick          # smoke (tiny, writes quick_check.json)
  python3 scheduler_c2b_ppo.py --verdict        # H-C2b verdict, recomputes composed val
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


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


drl = _load("sched_drl_c2b", "scheduler_v3_drl.py")
v3 = _load("sched_v3_c2b", "scheduler_v3.py")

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
OUT = os.path.join(HERE, "results_c2b")
COMPOSED_VAL_C1 = 0.990674   # results_c1/verdict_c1.txt; recomputed in --verdict

GAMMA = 0.99
LAM = 0.95
CLIP_EPS = 0.2
PPO_EPOCHS = 3
MINIBATCH = 256
VAL_COEF = 0.5
GRAD_CLIP = 0.5
LOGIT_L2 = 1e-3
RATIO_CLAMP = 5.0

GRID = [
    ((64, 64), 1e-3, "ppo64_lr1e3"),
    ((64, 64), 3e-4, "ppo64_lr3e4"),
]


class PVNet(nn.Module):
    """5-feature score head (C1 interface) + per-item value head."""

    def __init__(self, hidden):
        super().__init__()
        layers, din = [], 5
        for h in hidden:
            layers += [nn.Linear(din, h), nn.ReLU()]
            din = h
        self.trunk = nn.Sequential(*layers)
        self.score_head = nn.Linear(din, 1)
        self.val_head = nn.Linear(din, 1)

    def forward(self, x):
        return self.score_head(self.trunk(x)).squeeze(-1)

    def value(self, x):
        return self.val_head(self.trunk(x)).squeeze(-1)


def pl_logp_t(scores, idx):
    """Ordered Plackett-Luce log-prob, batched torch. scores (B,N), idx (B,k)."""
    B, N = scores.shape
    k = idx.shape[1]
    mask = torch.zeros(B, N, dtype=torch.bool, device=scores.device)
    logp = scores.new_zeros(B)
    for j in range(k):
        num = scores.gather(1, idx[:, j:j + 1]).squeeze(1)
        lse = torch.logsumexp(scores.masked_fill(mask, float("-inf")), dim=1)
        logp = logp + num - lse
        mask = mask.clone()
        mask.scatter_(1, idx[:, j:j + 1], True)
    return logp


def _lse_np(x):
    mx = float(x.max())
    return mx + float(np.log(np.exp(x - mx).sum()))


def pl_logp_np(scores, idx):
    """Same log-prob in numpy for rollout-time logging (O(k), running logZ).

    Removal identity logZ' = logZ + log1p(-exp(s - logZ)); exact masked
    recompute only when the removed mass dominates (numerical guard).
    """
    N = scores.shape[0]
    taken = np.zeros(N, dtype=bool)
    logZ = _lse_np(scores)
    logp = 0.0
    for j in idx:
        sj = float(scores[j])
        logp += sj - logZ
        x = sj - logZ
        taken[j] = True
        if x > -1e-8:
            m = scores.copy()
            m[taken] = -np.inf
            logZ = _lse_np(m)
        else:
            logZ = logZ + float(np.log1p(-np.exp(x)))
    return float(logp)


def selfcheck():
    rng = np.random.default_rng(12345)
    for _ in range(20):
        N = int(rng.integers(3, 30))
        k = int(rng.integers(1, N + 1))
        s = rng.normal(0.0, 1.0, N)
        keys = s + rng.gumbel(size=N)
        idx = np.argsort(-keys, kind="stable")[:k]
        lp_np = pl_logp_np(s, idx)
        st = torch.from_numpy(s.astype(np.float32)).unsqueeze(0)
        it = torch.from_numpy(idx.astype(np.int64)).unsqueeze(0)
        lp_t = float(pl_logp_t(st, it)[0].item())
        assert abs(lp_np - lp_t) < 1e-3, ("SELFCHECK FAIL", lp_np, lp_t)
    print("[selfcheck] pl_logp numpy/torch consistent", flush=True)


def gae_vec(rews, vals, v_last):
    Tn = rews.shape[0]
    adv = np.empty(Tn, dtype=np.float64)
    nxt = np.empty(Tn, dtype=np.float64)
    nxt[:-1] = vals[1:]
    nxt[-1] = v_last
    n = 0.0
    for t in range(Tn - 1, -1, -1):
        delta = float(rews[t]) + GAMMA * float(nxt[t]) - float(vals[t])
        n = delta + GAMMA * LAM * n
        adv[t] = n
    return adv


def train_arm(hidden, lr, device, seed_base, episodes, ep_len, ckpt_eps,
              val_seeds, val_T, log_every=2000):
    torch.manual_seed(seed_base)
    rng = np.random.default_rng(seed_base)
    net = PVNet(hidden).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    curves = {}
    ep_rewards = []
    nf_loss = 0
    nf_grad = 0
    lp_absmax = 0.0
    t0 = time.time()
    for ep in range(episodes):
        sigma = float(rng.choice(v3.SIGMAS))
        N = int(rng.choice(v3.NS))
        ep_seed = int(rng.integers(1, 2 ** 31 - 1))
        H, w = make_world(ep_seed, N, sigma)
        ch, u_succ = make_tables(ep_seed, N, ep_len)
        tier = "t1" if rng.random() < 0.5 else "t2"
        beta = 0.1 if rng.random() < 0.5 else 0.2
        p_g, p_b = v3.TIERS[tier]
        p_tab = np.where(ch == 1, p_g, p_b)
        d = 0.5 ** (1.0 / H)
        a = np.ones(N)
        last_obs = np.zeros(N, dtype=np.int64)
        k = max(1, int(np.ceil(N * beta)))
        wtil = (w / w.sum()).astype(np.float64)
        Fs = np.empty((ep_len, N, 5), dtype=np.float32)
        idxs = np.empty((ep_len, k), dtype=np.int64)
        logps = np.empty(ep_len, dtype=np.float32)
        rews = np.empty(ep_len, dtype=np.float32)
        vals = np.empty(ep_len, dtype=np.float32)
        rsum = 0.0
        for t in range(ep_len):
            age = (t - last_obs).astype(np.float64)
            p_cur = p_tab[t]
            F = feats(a, age, w, p_cur, d)
            with torch.no_grad():
                Ft = torch.from_numpy(F).to(device)
                s = net(Ft).cpu().numpy()
                vt = net.value(Ft).cpu().numpy()
            keys = s + rng.gumbel(size=N)
            idx = np.argsort(-keys, kind="stable")[:k]
            lp = pl_logp_np(s, idx)
            succ = u_succ[t, idx] < p_cur[idx]
            done = idx[succ]
            a[done] = 1.0
            last_obs[done] = t
            a *= d
            r = float(w @ a / w.sum())
            rsum += r
            Fs[t] = F
            idxs[t] = idx
            logps[t] = lp
            rews[t] = r
            vals[t] = float(vt @ wtil)
            alp = abs(lp)
            if alp > lp_absmax:
                lp_absmax = alp
        ageT = (ep_len - last_obs).astype(np.float64)
        FT = feats(a, ageT, w, p_tab[-1], d)
        with torch.no_grad():
            v_last = float(net.value(torch.from_numpy(FT).to(device)).cpu().numpy() @ wtil)
        adv = gae_vec(rews, vals, v_last)
        ret = (adv + vals).astype(np.float32)
        adv_n = ((adv - adv.mean()) / (adv.std() + 1e-8)).astype(np.float32)
        Fs_t = torch.from_numpy(Fs)
        idxs_t = torch.from_numpy(idxs)
        logps_t = torch.from_numpy(logps)
        adv_t = torch.from_numpy(adv_n)
        ret_t = torch.from_numpy(ret)
        wtil_t = torch.from_numpy(wtil.astype(np.float32))
        for _ in range(PPO_EPOCHS):
            perm = rng.permutation(ep_len)
            for st in range(0, ep_len, MINIBATCH):
                bi = perm[st:st + MINIBATCH]
                if len(bi) == 0:
                    continue
                xb = Fs_t[bi].reshape(-1, 5).to(device)
                sc = net(xb).reshape(len(bi), N)
                vv = net.value(xb).reshape(len(bi), N)
                V = (vv * wtil_t.to(device)).sum(1)
                lp_new = pl_logp_t(sc, idxs_t[bi].to(device))
                diff = torch.clamp(lp_new - logps_t[bi].to(device),
                                   -RATIO_CLAMP, RATIO_CLAMP)
                ratio = torch.exp(diff)
                A = adv_t[bi].to(device)
                s1 = ratio * A
                s2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * A
                pl = -torch.min(s1, s2).mean()
                vl = torch.nn.functional.mse_loss(V, ret_t[bi].to(device))
                loss = pl + VAL_COEF * vl + LOGIT_L2 * (sc * sc).mean()
                if not bool(torch.isfinite(loss)):
                    nf_loss += 1
                    opt.zero_grad()
                    continue
                opt.zero_grad()
                loss.backward()
                bad = False
                for p in net.parameters():
                    if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                        bad = True
                        break
                if bad:
                    nf_grad += 1
                    opt.zero_grad()
                    continue
                torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
                opt.step()
        ep_rewards.append(rsum / ep_len)
        if (ep + 1) % log_every == 0:
            tail = float(np.mean(ep_rewards[-100:]))
            print("progress ep=%d steps=%d mean_r_last100=%.6f wall=%.0fs "
                  "lp_absmax=%.2f nf_loss=%d nf_grad=%d"
                  % (ep + 1, (ep + 1) * ep_len, tail, time.time() - t0,
                     lp_absmax, nf_loss, nf_grad), flush=True)
        if (ep + 1) in ckpt_eps:
            v = val_mean_util(net, device, val_seeds, val_T)
            curves[(ep + 1) * ep_len] = v
            print("ckpt steps=%d val_util=%.6f wall=%.0fs"
                  % ((ep + 1) * ep_len, v, time.time() - t0), flush=True)
    return (net, time.time() - t0, ep_rewards, curves,
            {"nf_loss": nf_loss, "nf_grad": nf_grad,
             "lp_absmax": round(lp_absmax, 3)})


def run_arm(i, quick):
    hidden, lr, name = GRID[i]
    device = torch.device("cpu")
    seed_base = 877 + i
    print("[gates] pairing gates (v3_drl.pairing_gates on results_v3)", flush=True)
    drl.pairing_gates(os.path.join(HERE, "results_v3"))
    selfcheck()
    episodes, ep_len = EPISODES, EP_LEN
    ckpt_eps, val_seeds, val_T = CKPT_EPS, drl.VAL_SEEDS, VAL_T
    if quick:
        episodes, ep_len = 8, 200
        ckpt_eps, val_seeds, val_T = (8,), drl.VAL_SEEDS[:2], 300
    net, wall, rew, curves, diag = train_arm(hidden, lr, device, seed_base,
                                             episodes, ep_len, ckpt_eps,
                                             val_seeds, val_T)
    rec = {"arm": name, "hidden": list(hidden), "lr": lr, "seed_base": seed_base,
           "algo": "ppo_lite_pl_topk_gae", "gamma": GAMMA, "lam": LAM,
           "clip_eps": CLIP_EPS, "ppo_epochs": PPO_EPOCHS,
           "minibatch": MINIBATCH, "val_coef": VAL_COEF,
           "episodes": episodes, "ep_len": ep_len,
           "wall_s": round(wall, 1),
           "ep_reward_head": rew[:5], "ep_reward_tail": rew[-5:],
           "diag": diag,
           "curves": {str(kk): vv for kk, vv in curves.items()}}
    if quick:
        with open(os.path.join(OUT, "quick_check.json"), "w") as f:
            json.dump(rec, f, indent=1)
        print("QUICK OK %s wall=%.0fs curves=%s" % (name, wall, rec["curves"]),
              flush=True)
        return
    torch.save(net.state_dict(), os.path.join(OUT, "net_%s.pt" % name))
    with open(os.path.join(OUT, "curve_%s.json" % name), "w") as f:
        json.dump(rec, f, indent=1)
    print("ARM DONE %s wall=%.0fs" % (name, wall), flush=True)


def composed_fn(a, age, w, p_cur, d):
    return w * (1.0 - a) * p_cur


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


def verdict():
    recs = []
    for _, _, nm in GRID:
        p = os.path.join(OUT, "curve_%s.json" % nm)
        recs.append(json.load(open(p)))
    comp = val_of(composed_fn)
    lines = ["verdict_c2b (PREREG_C_20261212 C2b, rev 2026-12-12)",
             "algo: PPO-lite, Plackett-Luce top-k sampling, GAE(0.99,0.95), "
             "clip 0.2, 3 epochs, value baseline on shared 5-feature trunk",
             "G gates: v3_drl.pairing_gates passed before both arms "
             "(bitwise eval_loop == run_policy); pl_logp np/torch selfcheck passed",
             "composed val recomputed on VAL grid: %.6f (C1 record %s)"
             % (comp, COMPOSED_VAL_C1),
             "run1 (no stabilizers) diverged to all-NaN nets in both arms; "
             "archived in results_c2b/run1_nan_diverged/ -- its 0.270126 readings "
             "are the NaN-policy degenerate value, not a learned result"]
    for r in recs:
        cv = r["curves"]
        ep = float(list(cv.values())[-1])
        pk = max(cv.values())
        steps_pk = [k for k, v in cv.items() if v == pk][0]
        lines.append("arm %s: endpoint val %.6f | peak val %.6f at %s steps | "
                     "vs composed: endpoint %+0.6f, peak %+0.6f | diag=%s"
                     % (r["arm"], ep, pk, steps_pk, ep - comp, pk - comp,
                        json.dumps(r.get("diag", {}))))
        lines.append("  curves: %s" % json.dumps(cv))
    best_peak = max(max(r["curves"].values()) for r in recs)
    best_end = max(list(r["curves"].values())[-1] for r in recs)
    if best_peak > comp:
        lines.append("H-C2b verdict: REVERSED at peak (%.6f > composed %.6f) "
                     "-- report to user, do not bury" % (best_peak, comp))
    else:
        lines.append("H-C2b verdict: SUPPORTED (best peak %.6f, best endpoint "
                     "%.6f; PG family at 1e7 steps does not reach composed %.6f)"
                     % (best_peak, best_end, comp))
    txt = chr(10).join(lines) + chr(10)
    with open(os.path.join(OUT, "verdict_c2b.txt"), "w") as f:
        f.write(txt)
    print(txt, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=int, default=-1)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--verdict", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(OUT, exist_ok=True)
    if a.verdict:
        verdict()
    elif a.quick:
        run_arm(0, True)
    else:
        run_arm(a.arm, False)
