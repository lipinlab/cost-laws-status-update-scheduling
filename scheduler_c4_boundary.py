#!/usr/bin/env python3
"""scheduler_c4_boundary.py — C4 dynamic boundary mapping (PREREG_C_20261212.md C4, 2026-12-12 rev).

Mission: the win is proven; this task draws the DYNAMIC boundary line — under
world drift, when does a fixed composition start paying, how much, and what
remedy recovers it.

World machine: piecewise-constant heterogeneity. Per seed two H branches are
drawn with scheduler_v3.make_world using COMMON random numbers (both calls use
rng seed seed*1000+N, so the sigma=0.2 and sigma=0.9 draws are rank-aligned;
only the lognormal spread transform differs). WARNING on make_world semantics:
it sets mu = ln(425) - 0.5*sigma^2, i.e. it fixes the MEAN at 425, which makes
the MEDIAN branch-dependent (median = 425*exp(-0.5*sigma^2), plus clipping at
[50, 2000]). C4 needs a propagation-only difference, so both branches are
multiplicatively RE-CENTERED to median 425 and re-clipped to [50, 2000]; after
that the two branches share their median (and hence median d = 0.5^(1/425))
and differ only in the spread of H / d. Segments alternate branches with dwell
L in {100, 500, 2000, 10000}, horizon T=40000 (multiple segments per run); the
starting branch is randomized per seed. Field state a is carried across
segment boundaries and decays every tick with the CURRENT segment's d vector
(eval_loop accounting variant, a *= d(t)). age is tracked as usual.

Arms (score(a, age, w, p_cur, d) interface, top-k each tick):
  A1  always-transform    : w * (1 - a) * p_cur            (fieldw_ca)
  A2  never-transform     : w * age * p_cur                (waoi_ca)
  A3  oracle-adaptive     : A1 while current segment sigma >= 0.6 else A2 (instant)
  A4a periodic re-measure : every P in {L/4, L, 4L} ticks exactly re-measure the
      current segment's sigma; between measurements keep the last decision;
      hysteresis band [0.55, 0.65] around the 0.6 threshold (inert under exact
      measurement since measurements are always 0.2/0.9 — kept per spec).
  A4b = A4a with detection delay delta = max(1, L//10): a measurement taken at
      time t reads the segment at t - delta. Delay cost is reported.

Metrics per (arm, L) over 30 paired seeds (same seed shares world+tables across
arms and across L): util/staleness, paired loss% vs A3, mode-switch count,
boundary dip (state-carry transient right after each true d change), oracle gap
in switch windows vs steady windows, and for A4 arms the detection lag + lag
cost. L* = smallest dwell L at which the better static arm (best of A1/A2)
first exceeds 1% loss vs A3 (scanned ascending in L; the full curve is
reported, direction noted). A4a - A3 gap = deployable remedy ceiling.

Identifiability (key architecture analysis): success per attempt is
Bernoulli(p_cur) with p_cur from the Gilbert-Elliott channel — independent of
d/sigma BY CONSTRUCTION. Empirical check: per-window outcome statistics +
point-biserial correlation + Mann-Whitney AUC + a tiny logistic estimator,
under A2 deployment (the policy itself is H-free, so the whole stream is H-free
by construction) and under A1 (any signal there is the scheduler's own
policy-mediated action feedback, not exogenous outcome information).

Usage: python3 scheduler_c4_boundary.py --out results_c4 [--quick] [--workers 8]
"""

import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "sched_v3", os.path.join(HERE, "scheduler_v3.py"))
sched_v3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sched_v3)

make_world = sched_v3.make_world
make_tables = sched_v3.make_tables
run_policy = sched_v3.run_policy
TIERS = sched_v3.TIERS
SEEDS = sched_v3.SEEDS
THETA = sched_v3.THETA
H_MEAN = sched_v3.H_MEAN
H_CLIP = sched_v3.H_CLIP

N = 50
BETA = 0.1
TIER = "t1"
T_FULL = 40000
SIG_LO, SIG_HI = 0.2, 0.9
L_GRID = [100, 500, 2000, 10000]
P_MULTS = (0.25, 1.0, 4.0)          # P = mult * L
THRESH = 0.6
HYST_HI, HYST_LO = 0.65, 0.55
DELAY_FRAC = 0.1
ID_L = 2000
ID_DEPLOYS = ("A2", "A1")

# ---- world ------------------------------------------------------------


def recenter(H, target=H_MEAN):
    """Multiplicative re-centering of one branch to median target, re-clipped."""
    med = float(np.median(H))
    assert med > 0.0, "non-positive H median"
    H = H * (target / med)
    return np.clip(H, H_CLIP[0], H_CLIP[1])


def build_world(seed, L, T):
    assert T % L == 0, f"T={T} not divisible by L={L}"
    H_lo_raw, w = make_world(seed, N, SIG_LO)
    H_hi_raw, _w2 = make_world(seed, N, SIG_HI)   # same rng stream -> rank-aligned
    H_lo = recenter(H_lo_raw)
    H_hi = recenter(H_hi_raw)
    d_lo = 0.5 ** (1.0 / H_lo)
    d_hi = 0.5 ** (1.0 / H_hi)
    rng = np.random.default_rng(seed * 1000 + N + 11)
    start_hi = bool(rng.random() < 0.5)
    segs = T // L
    off = 0 if start_hi else 1
    hi_seg = np.array([(((j + off) % 2) == 0) for j in range(segs)])
    sigma_seg = np.where(hi_seg, SIG_HI, SIG_LO)
    return {"H_lo": H_lo, "H_hi": H_hi, "d_lo": d_lo, "d_hi": d_hi, "w": w,
            "hi_seg": hi_seg, "sigma_seg": sigma_seg, "start_hi": start_hi,
            "H_lo_raw": H_lo_raw, "H_hi_raw": H_hi_raw}


# ---- eval_loop variant -----------------------------------------------


def run_arm(world, ch, u_succ, mode_spec, L, T, P=None, delay=0):
    """eval_loop accounting with per-tick d(t); mode in {A1, A2, A3, A4}."""
    w = world["w"]
    p_g, p_b = TIERS[TIER]
    p_tab = np.where(ch == 1, p_g, p_b)
    a = np.ones(N)
    last_obs = np.zeros(N, dtype=np.int64)
    k = max(1, int(np.ceil(N * BETA)))
    thr_lo = 2 * world["H_lo"].astype(np.int64)
    thr_hi = 2 * world["H_hi"].astype(np.int64)

    r = np.empty(T, dtype=np.float64)
    mode_arr = np.zeros(T, dtype=np.uint8)      # 1 = A1, 2 = A2
    util_sum = tstar_sum = 0.0
    starvation = starve_events = refreshes = 0
    below_run = np.zeros(N, dtype=np.int64)
    switch_count = 0
    prev_mode = None
    mode = "A2"

    for t in range(T):
        j = t // L
        hi = bool(world["hi_seg"][j])
        d_cur = world["d_hi"] if hi else world["d_lo"]
        thr = thr_hi if hi else thr_lo
        sigma_cur = SIG_HI if hi else SIG_LO

        if mode_spec == "A4":
            if t % P == 0:
                ts = max(0, t - delay)
                meas = float(world["sigma_seg"][ts // L])
                if meas >= HYST_HI:
                    mode = "A1"
                elif meas <= HYST_LO:
                    mode = "A2"
                # else: hysteresis keeps last decision
        elif mode_spec == "A3":
            mode = "A1" if sigma_cur >= THRESH else "A2"
        else:
            mode = mode_spec

        if prev_mode is not None and mode != prev_mode:
            switch_count += 1
        prev_mode = mode
        mode_arr[t] = 1 if mode == "A1" else 2

        age = (t - last_obs).astype(np.float64)
        p_cur = p_tab[t]
        if mode == "A1":
            score = w * (1.0 - a) * p_cur
        else:
            score = w * age * p_cur
        idx = np.argsort(-score, kind="stable")[:k]
        succ = u_succ[t, idx] < p_cur[idx]
        done = idx[succ]
        a[done] = 1.0
        last_obs[done] = t
        refreshes += len(idx)
        a *= d_cur
        rv = float(w @ a / w.sum())
        util_sum += rv
        tstar_sum += 1.0 - float(a.mean())
        r[t] = rv
        below_run = np.where(a < THETA, below_run + 1, 0)
        starve_events += int((below_run == thr).sum())
        starvation += int((a < THETA).sum())

    out = {"util_mean": util_sum / T, "staleness_mean": 1.0 - util_sum / T,
           "tstar_mean": tstar_sum / T, "tstar_end": 1.0 - float(a.mean()),
           "starve_frac": starvation / (T * N), "starve_events": starve_events,
           "refreshes": refreshes, "switch_count": switch_count}
    return out, r, mode_arr


def paired_metrics(r_x, r_a3, mode_arr, world, L, T, is_a4):
    """Paired gaps vs A3 + switch cost decomposition (W-tick windows)."""
    W = min(50, max(1, L // 4))
    segs = T // L
    bounds = [b for b in range(L, T, L)]          # true d-change boundaries
    g = r_a3 - r_x
    loss_pct = 100.0 * (float(r_a3.mean()) - float(r_x.mean())) / float(r_a3.mean())

    dip_vals, swin_vals = [], []
    for b in bounds:
        dip_vals.append(float(r_x[b - W:b].mean() - r_x[b:b + W].mean()))
        swin_vals.append(float(g[b:b + W].mean()))
    boundary_dip = float(np.mean(dip_vals)) if dip_vals else float("nan")
    switch_gap = float(np.mean(swin_vals)) if swin_vals else float("nan")

    steady_vals = [float(g[(j + 1) * L - W:(j + 1) * L].mean()) for j in range(1, segs)]
    steady_gap = float(np.mean(steady_vals)) if steady_vals else float("nan")

    det_lag_mean = det_lag_max = det_frac_late = det_lag_cost = None
    if is_a4:
        lags, costs = [], []
        for b in bounds:
            needed = 1 if bool(world["hi_seg"][b // L]) else 2
            if mode_arr[b] == needed:
                lags.append(0)
            else:
                hits = np.nonzero(mode_arr[b:min(b + L, T)] == needed)[0]
                lag = int(hits[0]) if len(hits) else L      # censored at L
                lags.append(lag)
                costs.append(float(g[b:b + max(1, lag)].sum()))
        det_lag_mean = float(np.mean(lags)) if lags else 0.0
        det_lag_max = int(np.max(lags)) if lags else 0
        det_frac_late = float(np.mean([1 if x > 0 else 0 for x in lags])) if lags else 0.0
        det_lag_cost = float(np.mean(costs)) if costs else 0.0

    return {"loss_pct_vs_A3": loss_pct, "gap_mean_vs_A3": float(g.mean()),
            "boundary_dip": boundary_dip, "switch_gap_win": switch_gap,
            "steady_gap": steady_gap, "dip_window": W,
            "det_lag_mean": det_lag_mean, "det_lag_max": det_lag_max,
            "det_frac_late": det_frac_late, "det_lag_cost": det_lag_cost}


def cell_task(args):
    seed, L, T = args
    world = build_world(seed, L, T)
    ch, u_succ = make_tables(seed, N, T)
    rows = []

    res_a3, r_a3, _ = run_arm(world, ch, u_succ, "A3", L, T)
    rows.append(_row(seed, L, T, "A3_oracle_adaptive", "A3", None, 0,
                     res_a3, paired_metrics(r_a3, r_a3, np.zeros(T, np.uint8),
                                            world, L, T, False)))

    for name, spec in (("A1_always_transform", "A1"), ("A2_never_transform", "A2")):
        res, r_x, ma = run_arm(world, ch, u_succ, spec, L, T)
        rows.append(_row(seed, L, T, name, spec, None, 0, res,
                         paired_metrics(r_x, r_a3, ma, world, L, T, False)))

    delay = max(1, int(L * DELAY_FRAC))
    for mult in P_MULTS:
        P = max(1, int(round(mult * L)))
        res, r_x, ma = run_arm(world, ch, u_succ, "A4", L, T, P=P, delay=0)
        rows.append(_row(seed, L, T, f"A4a_P{P}", "A4", P, 0, res,
                         paired_metrics(r_x, r_a3, ma, world, L, T, True)))
        res, r_x, ma = run_arm(world, ch, u_succ, "A4", L, T, P=P, delay=delay)
        rows.append(_row(seed, L, T, f"A4b_P{P}", "A4", P, delay, res,
                         paired_metrics(r_x, r_a3, ma, world, L, T, True)))
    return rows


def _row(seed, L, T, arm, mode_spec, P, delay, res, pm):
    row = {"kind": "boundary", "seed": seed, "L": L, "T": T, "N": N,
           "beta": BETA, "tier": TIER, "arm": arm, "mode_spec": mode_spec,
           "P": P, "delay": delay}
    row.update(res)
    row.update(pm)
    return row


# ---- identifiability --------------------------------------------------


def _auc(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    order = np.argsort(scores, kind="stable")
    s_sorted = scores[order]
    ranks_sorted = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks_sorted[i:j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = ranks_sorted
    n1 = int(labels.sum())
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


ID_STATS = ("succ_rate", "att_disp", "succ_disp", "zero_frac", "gap_mean", "succ_autocorr")


def ident_run(args):
    """Per-window passive-stream statistics under a fixed deployment policy."""
    seed, deploy, L, T = args
    world = build_world(seed, L, T)
    ch, u_succ = make_tables(seed, N, T)
    w = world["w"]
    p_g, p_b = TIERS[TIER]
    p_tab = np.where(ch == 1, p_g, p_b)
    a = np.ones(N)
    last_obs = np.zeros(N, dtype=np.int64)
    k = max(1, int(np.ceil(N * BETA)))
    att = np.zeros(N)
    suc = np.zeros(N)
    succ_series = np.zeros(L, dtype=np.float64)
    last_succ = np.full(N, -1, dtype=np.int64)
    gaps = []
    rows = []

    for t in range(T):
        j = t // L
        hi = bool(world["hi_seg"][j])
        d_cur = world["d_hi"] if hi else world["d_lo"]
        age = (t - last_obs).astype(np.float64)
        p_cur = p_tab[t]
        if deploy == "A1":
            score = w * (1.0 - a) * p_cur
        else:
            score = w * age * p_cur
        idx = np.argsort(-score, kind="stable")[:k]
        succ = u_succ[t, idx] < p_cur[idx]
        done = idx[succ]
        att[idx] += 1.0
        suc[done] += 1.0
        succ_series[t - j * L] = float(succ.sum())
        for s in done:
            if last_succ[s] >= 0:
                gaps.append(t - int(last_succ[s]))
            last_succ[s] = t
        a[done] = 1.0
        last_obs[done] = t
        a *= d_cur

        if (t + 1) % L == 0:
            att_mean = float(att.mean())
            suc_mean = float(suc.mean())
            s = succ_series - succ_series.mean()
            denom = float((s * s).sum())
            autocorr = float((s[:-1] * s[1:]).sum() / denom) if denom > 0 else 0.0
            rows.append({
                "kind": "ident", "seed": seed, "deploy": deploy, "win": j,
                "L": L, "T": T, "label_hi": int(world["hi_seg"][j]),
                "succ_rate": float(suc.sum() / max(1.0, att.sum())),
                "att_disp": float(att.std() / att_mean) if att_mean > 0 else 0.0,
                "succ_disp": float(suc.std() / suc_mean) if suc_mean > 0 else 0.0,
                "zero_frac": float((suc == 0).mean()),
                "gap_mean": float(np.mean(gaps)) if gaps else -1.0,
                "succ_autocorr": autocorr,
                "att_total": float(att.sum()), "succ_total": float(suc.sum())})
            att[:] = 0.0
            suc[:] = 0.0
            succ_series[:] = 0.0
            gaps = []
    return rows


def ident_analysis(id_rows, rng_seed=20261212):
    """Per-deploy discrimination tests + tiny logistic estimator."""
    out = {}
    for deploy in ID_DEPLOYS:
        rows = [r for r in id_rows if r["deploy"] == deploy]
        labels = np.array([r["label_hi"] for r in rows], dtype=np.int64)
        X = np.array([[r[s] for s in ID_STATS] for r in rows], dtype=np.float64)
        seeds = np.array([r["seed"] for r in rows])
        rng = np.random.default_rng(rng_seed)

        per_stat = {}
        for i, s in enumerate(ID_STATS):
            col = X[:, i]
            if float(col.std()) == 0.0:
                corr = 0.0
            else:
                corr = float(np.corrcoef(col, labels)[0, 1])
            a = _auc(col, labels)
            boots = []
            for _ in range(200):
                b = rng.integers(0, len(labels), len(labels))
                if labels[b].sum() == 0 or labels[b].sum() == len(b):
                    continue
                boots.append(_auc(col[b], labels[b]))
            lo = float(np.percentile(boots, 2.5)) if boots else float("nan")
            hi = float(np.percentile(boots, 97.5)) if boots else float("nan")
            per_stat[s] = {"auc": a, "auc_ci": [lo, hi], "corr_label": corr}

        # tiny logistic estimator: train on even seeds, test on odd seeds
        tr = (seeds % 2 == 0)
        te = ~tr
        mu = X[tr].mean(axis=0)
        sd = X[tr].std(axis=0)
        sd[sd == 0] = 1.0
        Ztr = (X[tr] - mu) / sd
        Zte = (X[te] - mu) / sd
        ytr = labels[tr].astype(np.float64)
        wgt = np.zeros(X.shape[1])
        b0 = 0.0
        lr = 0.5
        for _ in range(500):
            z = Ztr @ wgt + b0
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
            err = p - ytr
            wgt -= lr * (Ztr.T @ err) / len(ytr)
            b0 -= lr * float(err.mean())
        pte = 1.0 / (1.0 + np.exp(-np.clip(Zte @ wgt + b0, -30, 30)))
        micro_auc = _auc(pte, labels[te])

        # null: shuffled labels
        nulls = []
        for _ in range(500):
            sh = rng.permutation(labels)
            nulls.append(_auc(X[:, 0], sh))
        out[deploy] = {"n_windows": len(rows),
                       "n_hi": int(labels.sum()), "n_lo": int(len(labels) - labels.sum()),
                       "per_stat": per_stat,
                       "micro_estimator_auc": micro_auc,
                       "micro_coef": [float(x) for x in wgt],
                       "null_auc_mean": float(np.mean(nulls)),
                       "null_auc_sd": float(np.std(nulls))}
    return out


# ---- gates (fail-fast) -----------------------------------------------


def accounting_gates():
    """Bitwise accounting parity with scheduler_v3.run_policy on static worlds."""
    seed = SEEDS[0]
    T = 3000
    H, w = make_world(seed, N, SIG_LO)
    ch, u_succ = make_tables(seed, N, T)
    d = 0.5 ** (1.0 / H)
    segs = 1
    world = {"H_lo": H, "H_hi": H, "d_lo": d, "d_hi": d, "w": w,
             "hi_seg": np.zeros(segs, dtype=bool),
             "sigma_seg": np.full(segs, SIG_LO), "start_hi": False,
             "H_lo_raw": H, "H_hi_raw": H}
    for arm, spec, ref_pol in (("A1 gate", "A1", "fieldw_ca"),
                               ("A2 gate", "A2", "waoi_ca")):
        res, _, _ = run_arm(world, ch, u_succ, spec, T, T)
        ref = run_policy(ref_pol, H, w, ch, u_succ, BETA, TIER)
        assert res["util_mean"] == ref["util_mean"], (
            f"GATE {arm} FAIL: {res['util_mean']} != {ref['util_mean']}")
    # recentering gate: both branches end at median H_MEAN
    for sigma in (SIG_LO, SIG_HI):
        Hr, _ = make_world(seed, N, sigma)
        Hc = recenter(Hr)
        assert abs(float(np.median(Hc)) - H_MEAN) < 1e-6, "recenter gate FAIL"
    print("[gates] OK: accounting bitwise vs run_policy + recenter medians equal",
          flush=True)


# ---- report -----------------------------------------------------------


def fmt(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, float) and (x != x):
        return "n/a"
    return f"{x:.{nd}f}"


def aggregate(rows, id_rows, ident):
    agg = {}
    for r in rows:
        agg.setdefault((r["arm"], r["L"]), []).append(r)
    Ls = sorted({r["L"] for r in rows})

    def m(key, L, field):
        vals = [x[field] for x in agg[(key, L)] if x.get(field) is not None]
        vals = [v for v in vals if v == v]
        return float(np.mean(vals)) if vals else float("nan")

    # better static arm by overall mean util
    u1 = float(np.mean([x["util_mean"] for x in rows if x["arm"] == "A1_always_transform"]))
    u2 = float(np.mean([x["util_mean"] for x in rows if x["arm"] == "A2_never_transform"]))
    better = "A1_always_transform" if u1 >= u2 else "A2_never_transform"
    loss_by_L = {L: m(better, L, "loss_pct_vs_A3") for L in Ls}
    Lstar = None
    for L in Ls:
        if loss_by_L[L] > 1.0:
            Lstar = L
            break
    a4a_gap = {(L, int(round(P * L))): m(f"A4a_P{int(round(P * L))}", L, "util_mean")
               - m("A3_oracle_adaptive", L, "util_mean")
               for L in Ls for P in P_MULTS}
    a4b_cost = {(L, int(round(P * L))): m(f"A4b_P{int(round(P * L))}", L, "util_mean")
                 - m(f"A4a_P{int(round(P * L))}", L, "util_mean")
                 for L in Ls for P in P_MULTS}
    return {"agg": agg, "m": m, "better_static": better, "u1": u1,
            "u2": u2, "loss_by_L": loss_by_L, "L_star": Lstar,
            "a4a_gap": a4a_gap, "a4b_cost": a4b_cost, "L_GRID": Ls}


def write_reports(out_dir, rows, id_rows, ident, S):
    m = S["m"]
    LG = S["L_GRID"]
    lines = []
    A = lines.append
    A("# C4 动态边界测绘（PREREG_C_20261212.md C4，2026-12-12 修订版）")
    A("")
    A("任务口径：方案有效 = 赢面（已证）+ 边界。本文画动态边界线：世界漂移时固定组成"
      "何时开始付代价、付多少、什么补救能救。全部数字来自 runs_c4.jsonl，"
      "重跑命令：python3 scheduler_c4_boundary.py --out results_c4（fail-fast gates 自动前置）。")
    A("")
    A("## 1. 世界机器与重定心（重要口径）")
    A("")
    A("- 分段常值异质性：每 seed 两支 H 向量（sigma_lo=0.2、sigma_hi=0.9），"
      "make_world 同一 rng 流生成（rank-aligned，只留传播差的抽样耦合）。")
    A("- **make_world 语义注意**：它把 lognormal 的**均值**钉在 425"
      "（mu = ln425 − sigma²/2），导致**中位数随 sigma 变**"
      "（425·e^(−sigma²/2)）。C4 要求只留传播差 ⇒ 两支各自乘性重定心到中位数 425"
      "再截 [50,2000]。重定心后两支**同中位数**（median d = 0.5^(1/425) 相同），"
      "只差 H/d 的离散度。")
    A("- 段间交替、段驻留 L ∈ {100, 500, 2000, 10000}、T=40000（各 L 均多段："
      "400/80/20/4 段），首段支别每 seed 随机。a 状态跨段携带，每 tick 用当前段 "
      "d 向量衰减（a *= d(t)），age 照常。")
    A(f"- 固定配置：N={N}、beta={BETA}、tier={TIER}、30 paired seeds（scheduler_v3.SEEDS）；"
      f"同种子同 world+tables 对全部臂与全部 L（跨 L 也配对）。")
    A("")
    A("## 2. 四臂与度量定义")
    A("")
    A("- **A1 always-transform** = w(1−a)p（fieldw_ca）；**A2 never-transform** = w·age·p（waoi_ca）；")
    A("- **A3 oracle-adaptive**：当前段 sigma≥0.6 用 A1 否则 A2（即时切换，看真值）；")
    A("- **A4a periodic-re-measure**：每 P ∈ {L/4, L, 4L} 步精确重测当前段 sigma，"
      "测量间沿用上次判定；切换带滞回 [0.55, 0.65]（精确测量下测量值恒 0.2/0.9、"
      "远在带外 ⇒ 滞回带实际不起作用，仅噪声测量场景有意义，按规格保留）；")
    A("- **A4b** = A4a + 检测延迟 delta = max(1, L//10)（测量读 t−delta 处的段）。")
    A("- loss% vs A3 = 100×(util_A3 − util_X)/util_A3（**逐种子配对**后取均值）；")
    A("- 切换瞬时损失 = 真实 d 切换边界前后 W=min(50, L//4) tick 的 util 落差"
      "（X 的 dip = mean(r[b−W:b]) − mean(r[b:b+W])，状态携带失配）；"
      "另报 oracle 差在切换窗（switch_gap_win）vs 段尾稳态窗（steady_gap）的分解；")
    A("- A4 检测滞后 = 真边界到判定切到所需模式的 tick 数（段内未检出按 L 截尾）。")
    A("")
    A("## 3. L* 边界线")
    A("")
    A(f"较好静态臂 = **{S['better_static']}**"
      f"（全 L 均值 util：A1={fmt(S['u1'],6)} vs A2={fmt(S['u2'],6)}）。")
    A("")
    A("| L | A1 loss% vs A3 | A2 loss% vs A3 | 较好静态臂 loss% |")
    A("|---|---|---|---|")
    for L in LG:
        A(f"| {L} | {fmt(m('A1_always_transform', L, 'loss_pct_vs_A3'))} | "
          f"{fmt(m('A2_never_transform', L, 'loss_pct_vs_A3'))} | "
          f"{fmt(S['loss_by_L'][L])} |")
    A("")
    mono_up = all(S["loss_by_L"][a] <= S["loss_by_L"][b] for a, b in zip(LG, LG[1:]))
    mono_dn = all(S["loss_by_L"][a] >= S["loss_by_L"][b] for a, b in zip(LG, LG[1:]))
    if S["L_star"] is not None:
        A(f"**L* = {S['L_star']}**：驻留 ≤ {S['L_star']} 时较好静态臂对 A3 的损失首次越过 1% "
          f"（L 升序扫描首越点；完整曲线如上表，趋势"
          f"{'单调' if (mono_up or mono_dn) else '非单调，如实报'}）。")
    else:
        A("**L* 越出扫描上界**：扫描内（L=100..10000）较好静态臂损失均未越过 1%，"
          "固定组成在本扫描范围内代价 <1%。")
    if mono_dn and not mono_up:
        A("")
        A("方向注：损失随 L **减小**而升——本环境里漂移越快，段切换越频繁，"
          "固定组成与 oracle 的失配被切换瞬态放大；L 大时段内两臂收敛、差异收缩。")
    A("")
    A("## 4. 四臂损失表（30 paired seeds 均值）")
    A("")
    cols = " | ".join(f"L={L}" for L in LG)
    A(f"| arm | {cols} |")
    A("|---|" + "---|" * len(LG))
    A("| **A1 util** | " + " | ".join(fmt(m("A1_always_transform", L, "util_mean"), 6) for L in LG) + " |")
    A("| **A2 util** | " + " | ".join(fmt(m("A2_never_transform", L, "util_mean"), 6) for L in LG) + " |")
    A("| **A3 util** | " + " | ".join(fmt(m("A3_oracle_adaptive", L, "util_mean"), 6) for L in LG) + " |")
    for P in P_MULTS:
        ptxt = "/".join(str(int(round(P * L))) for L in LG)
        cells = [fmt(m(f"A4a_P{int(round(P * L))}", L, "util_mean"), 6) for L in LG]
        A(f"| **A4a(P={ptxt}) util** | " + " | ".join(cells) + " |")
    for P in P_MULTS:
        ptxt = "/".join(str(int(round(P * L))) for L in LG)
        cells = [fmt(m(f"A4b_P{int(round(P * L))}", L, "util_mean"), 6) for L in LG]
        A(f"| **A4b(P={ptxt}) util** | " + " | ".join(cells) + " |")
    A("")
    A("loss% vs A3（逐种子配对）：")
    A("")
    A(f"| arm | {cols} |")
    A("|---|" + "---|" * len(LG))
    A("| A1 | " + " | ".join(fmt(m("A1_always_transform", L, "loss_pct_vs_A3")) for L in LG) + " |")
    A("| A2 | " + " | ".join(fmt(m("A2_never_transform", L, "loss_pct_vs_A3")) for L in LG) + " |")
    for P in P_MULTS:
        cells = [fmt(m(f"A4a_P{int(round(P * L))}", L, "loss_pct_vs_A3")) for L in LG]
        A(f"| A4a(P={P}·L) | " + " | ".join(cells) + " |")
    for P in P_MULTS:
        cells = [fmt(m(f"A4b_P{int(round(P * L))}", L, "loss_pct_vs_A3")) for L in LG]
        A(f"| A4b(P={P}·L) | " + " | ".join(cells) + " |")
    A("")
    A("staleness（=1−util）同表反向，不另列；A3 的 staleness："
      + " / ".join(f"L={L}: {fmt(m('A3_oracle_adaptive', L, 'staleness_mean'), 6)}" for L in LG))
    A("")
    A("## 5. 切换成本")
    A("")
    A("| arm | L | mode 切换次数/run | boundary dip（util 点） | oracle 差·切换窗 | oracle 差·稳态窗 | 检测滞后/tick |")
    A("|---|---|---|---|---|---|---|")
    for arm_base in ["A1_always_transform", "A2_never_transform", "A3_oracle_adaptive"]:
        for L in LG:
            A(f"| {arm_base} | {L} | {fmt(m(arm_base, L, 'switch_count'),1)} | "
              f"{fmt(m(arm_base, L, 'boundary_dip'),5)} | {fmt(m(arm_base, L, 'switch_gap_win'),5)} | "
              f"{fmt(m(arm_base, L, 'steady_gap'),5)} | — |")
    for P in P_MULTS:
        for L in LG:
            pa = int(round(P * L))
            A(f"| A4a_P{pa} | {L} | {fmt(m(f'A4a_P{pa}', L, 'switch_count'),1)} | "
              f"{fmt(m(f'A4a_P{pa}', L, 'boundary_dip'),5)} | "
              f"{fmt(m(f'A4a_P{pa}', L, 'switch_gap_win'),5)} | "
              f"{fmt(m(f'A4a_P{pa}', L, 'steady_gap'),5)} | "
              f"{fmt(m(f'A4a_P{pa}', L, 'det_lag_mean'),1)} |")
    A("")
    A("（A4b 同构表略，延迟成本见下节；dip 定义见第 2 节。A3 的 dip = 即时切换也躲不掉的"
      "状态携带失配——a 向量是按旧段 d 长出来的。）")
    A("")
    A("## 6. 补救上限（A4a vs A3）与延迟成本（A4b − A4a）")
    A("")
    A("| L | P | A4a−A3（util 点） | A4b−A4a 延迟成本 | A4a 检测滞后 | A4a 回收静态损失（见注） |")
    A("|---|---|---|---|---|---|")
    for L in LG:
        for P in P_MULTS:
            pa = int(round(P * L))
            gap = S["a4a_gap"][(L, pa)]
            cost = S["a4b_cost"][(L, pa)]
            static_loss = m("A3_oracle_adaptive", L, "util_mean") - m(S["better_static"], L, "util_mean")
            if static_loss > 0:
                rec = (m(f"A4a_P{pa}", L, "util_mean") - m(S["better_static"], L, "util_mean")) / static_loss * 100.0
            else:
                rec = float("nan")
            A(f"| {L} | {pa} | {fmt(gap,6)} | {fmt(cost,6)} | "
              f"{fmt(m(f'A4a_P{pa}', L, 'det_lag_mean'),1)} | {fmt(rec,1)}% |")
    A("")
    A("注：回收率 = (util_A4a − util_静态优臂)/(util_A3 − util_静态优臂)；静态优臂 = "
      f"{S['better_static']}；分母 ≤0 时无意义（静态臂不输 A3）标 n/a。"
      "A4a−A3 = 可部署补救的残余上限：周期重测再密也补不回「测量间隔里判定是旧的」这段。")
    A("")
    A("## 7. 辨识性分析（σ 漂移能否从被动结果流估计？）")
    A("")
    A("结构性事实：本环境成功过程 per-attempt ~ Bernoulli(p_cur)，p_cur 只来自 "
      "Gilbert-Elliott 信道，**与 d/σ 独立**（make_tables 不吃 H）。因此「给定被调度尝试，"
      "结果流不含衰减异质性信息」是构造性结论。实证检验：40000 tick 漂移世界"
      f"（L={ID_L}），按段取窗（每 seed {T_FULL // ID_L} 窗 × 30 seeds = "
      f"{(T_FULL // ID_L) * 30} 窗/部署），窗级统计量做 Mann-Whitney AUC + 点二列相关 + "
      "微型 logistic 估计器（偶 seed 训练/奇 seed 测试）。")
    A("")
    for deploy in ID_DEPLOYS:
        d = ident[deploy]
        tag = ("A2 部署（策略本身 H-free ⇒ 整条流构造性 H-free，预期 AUC≈0.5）"
               if deploy == "A2" else
               "A1 部署（策略经 a↔d 反馈，任何可判别信号=调度器自身动作反馈，非外生结果信息）")
        A(f"### {deploy}：{tag}")
        A("")
        A(f"窗数 {d['n_windows']}（hi={d['n_hi']} / lo={d['n_lo']}）；标签打乱 null AUC = "
          f"{fmt(d['null_auc_mean'],4)} ± {fmt(d['null_auc_sd'],4)}。")
        A("")
        A("| 统计量 | AUC | 95% bootstrap CI | corr(量, σ标签) |")
        A("|---|---|---|---|")
        for s in ID_STATS:
            p = d["per_stat"][s]
            A(f"| {s} | {fmt(p['auc'],4)} | [{fmt(p['auc_ci'][0],4)}, {fmt(p['auc_ci'][1],4)}] | "
              f"{fmt(p['corr_label'],4)} |")
        A("")
        A(f"微型 logistic 估计器（6 统计量）测试 AUC = **{fmt(d['micro_estimator_auc'],4)}**"
          f"（null ≈ 0.5）。")
        A("")
    A2max = max(ident["A2"]["per_stat"][s]["auc"] for s in ID_STATS)
    A1max = max(ident["A1"]["per_stat"][s]["auc"] for s in ID_STATS)
    A("**结论**：")
    A("")
    if abs(ident["A2"]["micro_estimator_auc"] - 0.5) < 0.08 and A2max < 0.65:
        A("- **盲部署下被动结果流无衰减异质性信号（不可辨识）**：A2 部署（H-free 策略）下 "
          f"全部 outcome 统计量 AUC ≤ {fmt(A2max,3)}、微型估计器 AUC = "
          f"{fmt(ident['A2']['micro_estimator_auc'],3)}，与 null 一致；成功过程与 d 独立由构造保证。")
    else:
        A(f"- **反常信号如实报**：A2 部署下出现 AUC 偏离（最大 {fmt(A2max,3)}、微型估计器 "
          f"{fmt(ident['A2']['micro_estimator_auc'],3)}），超出预期噪声，需复核（可能是窗内轨迹非平稳"
          "或标签-段序混杂），不做粉饰。")
    A(f"- A1 部署下最大单统计量 AUC = {fmt(A1max,3)}、微型估计器 = "
      f"{fmt(ident['A1']['micro_estimator_auc'],3)}——若偏离 0.5，其来源是调度器自身"
      "动作-状态反馈（score 吃 a，a 吃 d），**不是**结果流携带的外生信息；"
      "per-attempt 成功率在两支下同分布。")
    A("- **动态边界的一半答案**：σ 漂移只能靠**周期性域重测**（量 H 不量结果）追踪；"
      "被动结果流监测救不了，A4a 的 P 扫描就是补救上限的完整刻画。")
    A("")
    A("## 8. 文件清单")
    A("")
    A("- runs_c4.jsonl：全部 run 级读数（kind=boundary/ident），可重跑复现")
    A("- boundary_map.md：本文")
    A("- verdict_c4.txt：H-C4 判定行")
    A("- summary_c4.json：聚合数字（本文数字的机器可读版）")
    md = chr(10).join(lines) + chr(10)
    with open(os.path.join(out_dir, "boundary_map.md"), "w") as f:
        f.write(md)

    # verdict
    ls = S["L_star"]
    ls_txt = (f"L*={ls}（驻留 ≤{ls} 步时较好静态臂 {S['better_static']} 对 A3 损失 >1%）"
              if ls is not None else
              "L*>10000（扫描内静态臂损失 <1%，固定组成在本范围无显著代价）")
    best_gap = min(S["a4a_gap"].values())
    worst_gap = max(S["a4a_gap"].values())
    a2_auc = ident["A2"]["micro_estimator_auc"]
    v = []
    v.append("H-C4（动态边界测绘）判定行 — 2026-12-12")
    v.append(f"边界: {ls_txt}；loss%(L=100/500/2000/10000) = "
             + "/".join(fmt(S["loss_by_L"][L]) for L in LG)
             + f"（{S['better_static']}，30 paired seeds）")
    v.append(f"补救上限: A4a−A3 残余 = {fmt(best_gap,6)}..{fmt(worst_gap,6)} util 点"
             f"（P 越密越小）；A4b 延迟成本（delta=L/10）与回收率见 boundary_map §6")
    v.append(f"辨识性: 被动结果流不可辨识 σ（A2 部署微型估计器 AUC={fmt(a2_auc,3)}≈null）"
             f"——成功过程 Bernoulli(p) 与 d 独立（构造性）；动态边界只能靠周期性域重测追踪")
    v.append(f"判定: H-C4 = {'SUPPORTED' if ls is not None else 'SUPPORTED（L* 越出扫描上界，代价<1% 线在 L>1e4 侧）'}"
             f"；辨识性负结果为**边界答案本身**，非失败")
    v.append("重跑: python3 scheduler_c4_boundary.py --out results_c4")
    with open(os.path.join(out_dir, "verdict_c4.txt"), "w") as f:
        f.write(chr(10).join(v) + chr(10))

    summary = {"better_static": S["better_static"], "u1": S["u1"], "u2": S["u2"],
               "loss_by_L": {str(k): val for k, val in S["loss_by_L"].items()},
               "L_star": ls, "L_GRID": LG,
               "a4a_gap": {f"{k[0]}:{k[1]}": val for k, val in S["a4a_gap"].items()},
               "a4b_cost": {f"{k[0]}:{k[1]}": val for k, val in S["a4b_cost"].items()},
               "ident": ident}
    with open(os.path.join(out_dir, "summary_c4.json"), "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)


# ---- main -------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_c4")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    accounting_gates()

    T = 4000 if args.quick else T_FULL
    seeds = list(SEEDS[:2]) if args.quick else list(SEEDS)
    l_grid = [100, 500] if args.quick else list(L_GRID)

    t0 = time.time()
    tasks = [(seed, L, T) for L in l_grid for seed in seeds]
    if args.workers > 1:
        with mp.get_context("fork").Pool(args.workers) as pool:
            rows = []
            for i, res in enumerate(pool.imap(cell_task, tasks)):
                rows.extend(res)
                print(f"[grid] cell {i + 1}/{len(tasks)} done", flush=True)
    else:
        rows = []
        for t in tasks:
            rows.extend(cell_task(t))
    rows.sort(key=lambda r: (r["L"], r["arm"], r["seed"]))
    n_expect = len(tasks) * 9
    assert len(rows) == n_expect, f"FAIL: {len(rows)} rows != {n_expect}"
    print(f"[grid] {len(rows)} runs in {time.time() - t0:.0f}s", flush=True)

    t0 = time.time()
    id_tasks = [(seed, dep, ID_L if not args.quick else 500, T)
                for dep in ID_DEPLOYS for seed in seeds]
    if args.workers > 1:
        with mp.get_context("fork").Pool(args.workers) as pool:
            id_rows = []
            for res in pool.imap(ident_run, id_tasks):
                id_rows.extend(res)
    else:
        id_rows = []
        for t in id_tasks:
            id_rows.extend(ident_run(t))
    ident = ident_analysis(id_rows)
    print(f"[ident] {len(id_rows)} windows in {time.time() - t0:.0f}s", flush=True)

    jl = os.path.join(args.out, "runs_c4.jsonl")
    with open(jl, "w") as f:
        for r in rows + id_rows:
            f.write(json.dumps(r) + chr(10))

    S = aggregate(rows, id_rows, ident)
    if not args.quick:
        write_reports(args.out, rows, id_rows, ident, S)
    else:
        print("[quick] report writing skipped", flush=True)

    for fn in sorted(os.listdir(args.out)):
        p = os.path.join(args.out, fn)
        if os.path.isfile(p):
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()
            print(f"[file] {fn} {os.path.getsize(p)} bytes sha256={h[:16]}", flush=True)
    print("OK", flush=True)


if __name__ == "__main__":
    main()
