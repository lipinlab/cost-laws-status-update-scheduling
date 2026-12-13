#!/usr/bin/env python3
"""scheduler_c3_factorial.py -- C3 full-factorial decomposition (PREREG_C_20261212.md, C3).

Eight-subset score spec on the SAME paired world/tables as scheduler_v3
(imported via __file__, L09) with the SAME accounting ring eval_loop from
scheduler_v3_drl (reused verbatim; bitwise-equal to run_policy per its own gates):

  subset  score(a, age, w, p_cur, d)      source
  empty   age                             results_v3 aoi_blind    (reused)
  C       age * p_cur                     results_v3 aoi_ca       (reused)
  W       w * age                         NEW arm
  T       1 - a                           NEW arm (a = d^age, i.e. 1 - d^age)
  CW      w * age * p_cur                 results_v3 waoi_ca      (reused)
  CT      (1 - a) * p_cur                 NEW arm
  WT      w * (1 - a)                     results_v3 fieldw_blind (reused)
  CWT     w * (1 - a) * p_cur             results_v3 fieldw_ca    (reused)

Stages (each fail-fast):
  gates  : G gate -- eval_loop reruns of empty and CWT on 2 cells x 30 seeds must
           match results_v3/scheduler_v3.jsonl util_mean BITWISE; mismatch stops.
  run    : 3 new arms over every (seed,N,sigma,beta,tier,T) combo of the v3 jsonl
           -> results_c3/factorial.jsonl (row format mirrors scheduler_v3.jsonl).
           Resume-safe: rows already present are skipped.
  analyze: per-seed Shapley +- t SE (30 seeds), six-order staleness ladders
           (manuscript caliber: relative step of the running staleness level),
           consistency gate vs registered 28.7/22.5/5.2 at the reference cell
           (N=50, sigma=0.9, beta=0.1, t1), H-C3 verdict
           -> results_c3/shapley_table.md, six_orders.txt, verdict_c3.txt

Usage: python3 scheduler_c3_factorial.py [--stage all|gates|run|analyze]
"""

import argparse
import importlib.util
import itertools
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sched_v3 = _load("sched_v3_c3", "scheduler_v3.py")
sched_drl = _load("sched_v3_drl_c3", "scheduler_v3_drl.py")

make_world = sched_v3.make_world
make_tables = sched_v3.make_tables
eval_loop = sched_drl.eval_loop  # accounting ring reused directly (L09 pairing)

SEEDS = sched_v3.SEEDS
NS = sched_v3.NS
SIGMAS = sched_v3.SIGMAS
BETAS = sched_v3.BETAS
TIERS = sched_v3.TIERS

V3_JL = os.path.join(HERE, "results_v3", "scheduler_v3.jsonl")
OUT_DIR = os.path.join(HERE, "results_c3")
C3_JL = os.path.join(OUT_DIR, "factorial.jsonl")
GATE_JSON = os.path.join(OUT_DIR, "gate_g.json")

def t_crit(df):
    # two-sided 95% Student t critical value (scipy if present, else fixed table)
    try:
        from scipy import stats
        return float(stats.t.ppf(0.975, df))
    except Exception:
        table = {15: 2.131449546, 29: 2.045229642, 31: 2.039513446}
        if df not in table:
            raise SystemExit("FAIL: no t critical value for df={}".format(df))
        return table[df]
BOOT_N = 10000
BOOT_SEED = 20261212

REF_CELL = (50, 0.9, 0.1, "t1")            # (N, sigma, beta, tier): manuscript reference cell
REG_RUNGS = (28.7, 22.5, 5.2)              # registered C->W->T ladder (relative steps of running)
REG_LEVELS = (0.03014, 0.02148, 0.01664, 0.01577)  # verdicts_v3.md staleness levels
REG_TOL_PT = 0.1                           # Table V asserts 5.2 +/- 0.1 -> tolerance in percentage points
REG_ORDER = ("C", "W", "T")                # registered: channel > weight > transform

NEW_ARMS = {
    "W": lambda a, age, w, p, d: w * age,
    "T": lambda a, age, w, p, d: 1.0 - a,
    "CT": lambda a, age, w, p, d: (1.0 - a) * p,
}
GATE_ARMS = {
    "empty": lambda a, age, w, p, d: age,
    "CWT": lambda a, age, w, p, d: w * (1.0 - a) * p,
}
ARM_SCORE = {
    "empty": "age", "C": "age*p_cur", "W": "w*age", "T": "1-a",
    "CW": "w*age*p_cur", "CT": "(1-a)*p_cur", "WT": "w*(1-a)",
    "CWT": "w*(1-a)*p_cur",
}
OLD_MAP = {"empty": "aoi_blind", "C": "aoi_ca", "CW": "waoi_ca",
           "WT": "fieldw_blind", "CWT": "fieldw_ca"}
SUBSETS = ("empty", "C", "W", "T", "CW", "CT", "WT", "CWT")
PAIR_LABEL = {frozenset(("C", "W")): "CW", frozenset(("C", "T")): "CT",
              frozenset(("W", "T")): "WT"}


def load_v3():
    rows = [json.loads(l) for l in open(V3_JL) if l.strip()]
    idx = {}
    per_combo = {}
    for r in rows:
        key = (r["policy"], r["seed"], r["N"], r["sigma"], r["beta"], r["tier"])
        if key in idx:
            raise SystemExit("FAIL: duplicate v3 row " + str(key))
        idx[key] = r
        ck = (r["seed"], r["N"], r["sigma"], r["beta"], r["tier"], r["T"])
        per_combo.setdefault(ck, set()).add(r["policy"])
    for ck, pols in per_combo.items():
        if len(pols) != 6:
            raise SystemExit("FAIL: v3 combo {} has {} policies".format(ck, len(pols)))
    combos = set(per_combo.keys())
    return rows, idx, combos


def stage_gates():
    """G gate (fail-fast): eval_loop(empty/CWT) util_mean bitwise == jsonl rows."""
    rows, idx, combos = load_v3()
    cells = [(50, 0.9, 0.1, "t1"), (200, 0.6, 0.2, "t2")]
    report = {"cells": [], "seeds_per_cell": len(SEEDS), "arms": sorted(GATE_ARMS),
              "checks": 0, "criterion": "util_mean bitwise ==", "ok": True}
    for (N, sigma, beta, tier) in cells:
        for seed in SEEDS:
            ref_any = idx[("aoi_blind", seed, N, sigma, beta, tier)]
            T = ref_any["T"]
            H, w = make_world(seed, N, sigma)
            ch, u_succ = make_tables(seed, N, T)
            for arm, fn in GATE_ARMS.items():
                ref = idx[(OLD_MAP[arm], seed, N, sigma, beta, tier)]
                res = eval_loop(fn, H, w, ch, u_succ, beta, tier)
                report["checks"] += 1
                if res["util_mean"] != ref["util_mean"]:
                    report["ok"] = False
                    with open(GATE_JSON, "w") as f:
                        json.dump(report, f, indent=1)
                    raise SystemExit(
                        "FAIL G gate: arm={} cell=(N={},sigma={},beta={},tier={}) "
                        "seed={} eval_loop={} jsonl={}".format(
                            arm, N, sigma, beta, tier, seed,
                            res["util_mean"], ref["util_mean"]))
        report["cells"].append([N, sigma, beta, tier])
        print("[gates] cell (N={},sigma={},beta={},tier={}) bitwise OK "
              "({} seeds x {} arms)".format(N, sigma, beta, tier,
                                            len(SEEDS), len(GATE_ARMS)), flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(GATE_JSON, "w") as f:
        json.dump(report, f, indent=1)
    print("[gates] G GATE PASS: {} bitwise util_mean checks".format(report["checks"]),
          flush=True)


def stage_run():
    rows, idx, combos = load_v3()
    os.makedirs(OUT_DIR, exist_ok=True)
    done = set()
    if os.path.exists(C3_JL):
        for l in open(C3_JL):
            if l.strip():
                r = json.loads(l)
                done.add((r["policy"], r["seed"], r["N"], r["sigma"],
                          r["beta"], r["tier"], r["T"]))
    ordered = sorted(combos, key=lambda c: (c[1], c[2], c[0], c[3], c[4], c[5]))
    n_new = 0
    t0 = time.time()
    cur_world = None
    with open(C3_JL, "a") as f:
        for ci, (seed, N, sigma, beta, tier, T) in enumerate(ordered):
            pending = [arm for arm in NEW_ARMS
                       if (arm, seed, N, sigma, beta, tier, T) not in done]
            if pending:
                wkey = (seed, N, sigma, T)
                if wkey != cur_world:
                    H, w = make_world(seed, N, sigma)
                    ch, u_succ = make_tables(seed, N, T)
                    cur_world = wkey
                for arm in pending:
                    res = eval_loop(NEW_ARMS[arm], H, w, ch, u_succ, beta, tier)
                    row = {"N": N, "sigma": sigma, "seed": seed, "beta": beta,
                           "tier": tier, "policy": arm, "T": T,
                           "score": ARM_SCORE[arm]}
                    row.update(res)
                    f.write(json.dumps(row) + "\n")
                    n_new += 1
                f.flush()
            if (ci + 1) % 48 == 0:
                print("[run] {}/{} combos, {} new rows, {:.0f}s".format(
                    ci + 1, len(ordered), n_new, time.time() - t0), flush=True)
    total = sum(1 for l in open(C3_JL) if l.strip())
    expected = len(combos) * len(NEW_ARMS)
    if total != expected:
        raise SystemExit("FAIL run: factorial.jsonl has {} rows, expected {}".format(
            total, expected))
    print("[run] OK: {} new rows appended -> {} ({:.0f}s); completeness {} == "
          "{} combos x {} arms".format(n_new, C3_JL, time.time() - t0,
                                       total, len(combos), len(NEW_ARMS)), flush=True)


def mean_se(vals):
    n = len(vals)
    mu = sum(vals) / n
    var = sum((v - mu) ** 2 for v in vals) / (n - 1)
    return mu, math.sqrt(var / n)


def shapley(v):
    """3-player Shapley on dict v of the 8 subset values (subset labels)."""
    phi = {}
    phi["C"] = ((1.0 / 3.0) * (v["C"] - v["empty"])
                + (1.0 / 6.0) * (v["CW"] - v["W"])
                + (1.0 / 6.0) * (v["CT"] - v["T"])
                + (1.0 / 3.0) * (v["CWT"] - v["WT"]))
    phi["W"] = ((1.0 / 3.0) * (v["W"] - v["empty"])
                + (1.0 / 6.0) * (v["CW"] - v["C"])
                + (1.0 / 6.0) * (v["WT"] - v["T"])
                + (1.0 / 3.0) * (v["CWT"] - v["CT"]))
    phi["T"] = ((1.0 / 3.0) * (v["T"] - v["empty"])
                + (1.0 / 6.0) * (v["CT"] - v["C"])
                + (1.0 / 6.0) * (v["WT"] - v["W"])
                + (1.0 / 3.0) * (v["CWT"] - v["CW"]))
    return phi


def stage_analyze():
    t_start = time.time()
    rows, idx, combos = load_v3()
    val = {}
    for (pol, seed, N, sigma, beta, tier), r in idx.items():
        for sub, p in OLD_MAP.items():
            if p == pol:
                val[(sub, seed, N, sigma, beta, tier)] = r["util_mean"]
    seen_new = set()
    for l in open(C3_JL):
        if not l.strip():
            continue
        r = json.loads(l)
        key = (r["policy"], r["seed"], r["N"], r["sigma"], r["beta"], r["tier"])
        if key in seen_new:
            raise SystemExit("FAIL: duplicate new row " + str(key))
        if r["policy"] not in NEW_ARMS:
            raise SystemExit("FAIL: unexpected new arm " + str(r["policy"]))
        seen_new.add(key)
        val[key] = r["util_mean"]
    cells = sorted(set((r["N"], r["sigma"], r["beta"], r["tier"]) for r in rows))
    n_missing = sum(1 for (N, s, b, t) in cells for seed in SEEDS for sub in SUBSETS
                    if (sub, seed, N, s, b, t) not in val)
    if n_missing:
        raise SystemExit("FAIL analyze: {} missing subset values".format(n_missing))
    print("[analyze] grid complete: {} cells x {} seeds x 8 subsets".format(
        len(cells), len(SEEDS)), flush=True)

    # ---- Shapley per (cell, seed), util scale; staleness identity + efficiency checks
    phi = {}
    for (N, s, b, t) in cells:
        for seed in SEEDS:
            v = {sub: val[(sub, seed, N, s, b, t)] for sub in SUBSETS}
            st = {sub: 1.0 - v[sub] for sub in SUBSETS}
            ps = shapley(v)
            qs = shapley(st)
            for lab in ("C", "W", "T"):
                if abs(qs[lab] + ps[lab]) > 1e-9:
                    raise SystemExit("FAIL: staleness identity broken at "
                                     + str((N, s, b, t, seed)))
            if abs((ps["C"] + ps["W"] + ps["T"]) - (v["CWT"] - v["empty"])) > 1e-9:
                raise SystemExit("FAIL: Shapley efficiency broken at "
                                 + str((N, s, b, t, seed)))
            phi[(N, s, b, t, seed)] = ps

    cell_stats = {}
    for ck in cells:
        stat = {}
        for lab in ("C", "W", "T"):
            xs = [phi[(ck[0], ck[1], ck[2], ck[3], seed)][lab] for seed in SEEDS]
            stat[lab] = mean_se(xs)
        cell_stats[ck] = stat
    pooled = {}
    for lab in ("C", "W", "T"):
        xs = [sum(phi[(ck[0], ck[1], ck[2], ck[3], seed)][lab] for ck in cells)
              / len(cells) for seed in SEEDS]
        mu, se = mean_se(xs)
        pooled[lab] = (mu, se, xs)
    pooled_order = tuple(sorted(("C", "W", "T"),
                                key=lambda lab: -pooled[lab][0]))
    n_cells_strict = sum(1 for ck in cells
                         if cell_stats[ck]["C"][0] > cell_stats[ck]["W"][0]
                         > cell_stats[ck]["T"][0])

    # ---- shapley_table.md
    L = []
    L.append("# C3 Shapley decomposition (PREREG_C_20261212.md C3)")
    L.append("")
    L.append("Generated by scheduler_c3_factorial.py (analyze stage). "
             "30 paired seeds x {} cells x T=5000; grid = results_v3/scheduler_v3.jsonl "
             "combos replicated.".format(len(cells)))
    L.append("")
    L.append("## 口径声明")
    L.append("- v = util_mean (per seed, per cell). staleness = 1 - util (exact complement).")
    L.append("- Shapley computed per seed per cell on v=util; reported mean +/- t*SE "
             "(df=29, t=2.0452) over 30 seeds.")
    L.append("- staleness-scale table below = util-scale table with sign flipped: "
             "v_stal = 1 - v_util is affine, so phi^stal = -phi^util exactly "
             "(numerically verified to 1e-9). The two tables are one consistent account.")
    L.append("- Subset values: empty/C/CW/WT/CWT reuse results_v3/scheduler_v3.jsonl rows "
             "(aoi_blind/aoi_ca/waoi_ca/fieldw_blind/fieldw_ca); W/T/CT are the new arms "
             "in results_c3/factorial.jsonl (score formulas: W=w*age, T=1-a, CT=(1-a)*p_cur).")
    L.append("")
    L.append("## Formula (3-player Shapley, n=3 weights 1/3, 1/6, 1/6, 1/3)")
    L.append("phi_C = (1/3)[v(C)-v(empty)] + (1/6)[v(CW)-v(W)] + (1/6)[v(CT)-v(T)] "
             "+ (1/3)[v(CWT)-v(WT)]")
    L.append("phi_W = (1/3)[v(W)-v(empty)] + (1/6)[v(CW)-v(C)] + (1/6)[v(WT)-v(T)] "
             "+ (1/3)[v(CWT)-v(CT)]")
    L.append("phi_T = (1/3)[v(T)-v(empty)] + (1/6)[v(CT)-v(C)] + (1/6)[v(WT)-v(W)] "
             "+ (1/3)[v(CWT)-v(CW)]")
    L.append("Efficiency check phi_C+phi_W+phi_T = v(CWT)-v(empty): verified per seed "
             "(tol 1e-9).")
    L.append("")
    for scale, sign, title in ((1.0, 1.0, "v=util (primary)"),
                               (1.0, -1.0, "v=staleness=1-util (consistent table, "
                                           "phi^stal = -phi^util)")):
        L.append("## Per-cell Shapley ({})".format(title))
        L.append("")
        L.append("| N | sigma | beta | tier | phi_C | phi_W | phi_T | order |")
        L.append("|---|-------|------|------|-------|-------|-------|-------|")
        for ck in cells:
            stat = cell_stats[ck]
            order = ">".join(sorted(("C", "W", "T"),
                                    key=lambda lab: -stat[lab][0]))
            L.append("| {} | {} | {} | {} | {:.6f} +/- {:.6f} | {:.6f} +/- {:.6f} | "
                     "{:.6f} +/- {:.6f} | {} |".format(
                         ck[0], ck[1], ck[2], ck[3],
                         sign * stat["C"][0], stat["C"][1],
                         sign * stat["W"][0], stat["W"][1],
                         sign * stat["T"][0], stat["T"][1], order))
        L.append("| pooled | mean over {} cells, per-seed then 30-seed t | | | "
                 "{:.6f} +/- {:.6f} | {:.6f} +/- {:.6f} | {:.6f} +/- {:.6f} | {} |".format(
                     len(cells),
                     sign * pooled["C"][0], pooled["C"][1],
                     sign * pooled["W"][0], pooled["W"][1],
                     sign * pooled["T"][0], pooled["T"][1],
                     ">".join(pooled_order)))
        L.append("")
    L.append("## Per-seed pooled Shapley values (v=util, mean over cells; "
             "the t-SE above is computed on these 30 values)")
    L.append("")
    L.append("| seed | phi_C | phi_W | phi_T |")
    L.append("|------|-------|-------|-------|")
    for i, seed in enumerate(SEEDS):
        L.append("| {} | {:.6f} | {:.6f} | {:.6f} |".format(
            seed, pooled["C"][2][i], pooled["W"][2][i], pooled["T"][2][i]))
    L.append("")
    L.append("## H-C3 ordering snapshot")
    L.append("- pooled Shapley order (v=util): {}".format(" > ".join(pooled_order)))
    L.append("- registered order (H-C3): channel > weight > transform = C > W > T")
    L.append("- cells with strict C > W > T: {}/{}".format(n_cells_strict, len(cells)))
    with open(os.path.join(OUT_DIR, "shapley_table.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("[analyze] shapley_table.md written", flush=True)

    # ---- six orders ladder (staleness, manuscript caliber)
    rng = np.random.default_rng(BOOT_SEED)
    orders = list(itertools.permutations(["C", "W", "T"]))
    S = []
    S.append("C3 six-order ladders (PREREG_C_20261212.md C3) -- "
             "scheduler_c3_factorial.py (analyze stage)")
    S.append("")
    S.append("口径声明:")
    S.append("- staleness = 1 - util_mean (per seed, per cell); ladder defined on "
             "staleness (manuscript caliber). util table = 1 - staleness (exact "
             "complement, same account, not re-listed).")
    S.append("- rung_i point estimate = relative drop of the staleness level of that "
             "step vs the previous rung's level, computed on the 30-seed mean levels "
             "(ratio-of-means; same caliber as verdicts_v3.md registered values "
             "28.7/22.5/5.2). Values in percent.")
    S.append("- rom +- = bootstrap SE of the ratio-of-means estimator "
             "(B={} resamples of the 30 seeds, rng seed {}).".format(BOOT_N, BOOT_SEED))
    S.append("- psr = per-seed ratio mean +/- t*SE (df=29) -- alternate aggregation; "
             "late rungs can differ visibly from rom (mean-of-ratios vs ratio-of-means); "
             "registered caliber is rom.")
    S.append("- rung path for order X->Y->Z: empty -> X -> XY -> CWT "
             "(XY = the pair subset).")
    S.append("")
    ref_rom = None
    order_summary = []
    for order in orders:
        x, y, z = order
        seq = ["empty", x, PAIR_LABEL[frozenset((x, y))], "CWT"]
        S.append("=== order {} -> {} -> {} : path {} -> {} -> {} -> {} ===".format(
            x, y, z, seq[0], seq[1], seq[2], seq[3]))
        rom_sum = [[], [], []]
        for ck in cells:
            N, s, b, t = ck
            levs = [np.array([1.0 - val[(sub, seed, N, s, b, t)] for seed in SEEDS])
                    for sub in seq]
            for lv in levs:
                if not (lv > 0).all():
                    raise SystemExit("FAIL: non-positive staleness level at " + str(ck))
            rom, bse, psr = [], [], []
            for i in range(3):
                prev, cur = levs[i], levs[i + 1]
                r = (prev.mean() - cur.mean()) / prev.mean() * 100.0
                rom.append(r)
                rom_sum[i].append(r)
                idxs = rng.integers(0, len(SEEDS), size=(BOOT_N, len(SEEDS)))
                pm = prev[idxs].mean(axis=1)
                cm = cur[idxs].mean(axis=1)
                bm = (pm - cm) / pm * 100.0
                bse.append(float(np.std(bm, ddof=1)))
                ratio = (prev - cur) / prev * 100.0
                mu, se = mean_se([float(vv) for vv in ratio])
                psr.append((mu, t_crit(len(SEEDS) - 1) * se))
            tag = " (REF)" if ck == REF_CELL else ""
            parts = []
            for i in range(3):
                parts.append("r{} rom {:.2f} +- {:.2f} | psr {:.2f} +- {:.2f}".format(
                    i + 1, rom[i], bse[i], psr[i][0], psr[i][1]))
            S.append("N={} sigma={} beta={} tier={}{} | {} | {} | {}".format(
                N, s, b, t, tag, parts[0], parts[1], parts[2]))
            if order == ("C", "W", "T") and ck == REF_CELL:
                ref_rom = (rom, bse, psr, [float(lv.mean()) for lv in levs])
        summ = []
        for i in range(3):
            mu, se = mean_se(rom_sum[i])
            summ.append((mu, t_crit(len(cells) - 1) * se))
        order_summary.append((order, summ))
        S.append("summary over {} cells: r1 {:.2f} +- {:.2f} | r2 {:.2f} +- {:.2f} | "
                 "r3 {:.2f} +- {:.2f} (mean rom over cells +- t*SE, df={})".format(
                     len(cells),
                     summ[0][0], summ[0][1], summ[1][0], summ[1][1],
                     summ[2][0], summ[2][1], len(cells) - 1))
        S.append("")
    S.append("=== registered order C->W->T, reference cell detail ===")
    rom, bse, psr, levm = ref_rom
    S.append("levels (staleness, 30-seed mean): empty={:.6f} C={:.6f} CW={:.6f} "
             "CWT={:.6f}".format(levm[0], levm[1], levm[2], levm[3]))
    S.append("registered levels (verdicts_v3.md): {:.5f} {:.5f} {:.5f} {:.5f}".format(
        *REG_LEVELS))
    S.append("rungs rom: {:.2f} / {:.2f} / {:.2f}  (registered 28.7 / 22.5 / 5.2)".format(
        rom[0], rom[1], rom[2]))
    S.append("rungs psr (alternate aggregation): {:.2f} +- {:.2f} / {:.2f} +- {:.2f} / "
             "{:.2f} +- {:.2f}".format(psr[0][0], psr[0][1], psr[1][0], psr[1][1],
                                       psr[2][0], psr[2][1]))
    with open(os.path.join(OUT_DIR, "six_orders.txt"), "w") as f:
        f.write("\n".join(S) + "\n")
    print("[analyze] six_orders.txt written", flush=True)

    # ---- consistency gate + H-C3 verdict
    rom, bse, psr, levm = ref_rom
    V = []
    V.append("C3 verdict (PREREG_C_20261212.md C3) -- scheduler_c3_factorial.py")
    V.append("generated: {}".format(time.strftime("%Y-%m-%d %H:%M:%S")))
    V.append("")
    if os.path.exists(GATE_JSON):
        g = json.load(open(GATE_JSON))
        V.append("G gate: {} -- {} bitwise util_mean checks "
                 "(2 cells x {} seeds x 2 arms: empty, CWT) vs results_v3 jsonl.".format(
                     "PASS" if g.get("ok") else "FAIL", g.get("checks"),
                     g.get("seeds_per_cell")))
    else:
        V.append("G gate: not run in this invocation (no gate_g.json); run --stage gates.")
    V.append("")
    V.append("Consistency gate -- registered order C->W->T at reference cell "
             "N=50 sigma=0.9 beta=0.1 t1 (manuscript caliber: ratio of 30-seed mean "
             "staleness levels; tolerance {}pt = Table V 5.2 +/- 0.1):".format(REG_TOL_PT))
    V.append("  levels: empty={:.6f} C={:.6f} CW={:.6f} CWT={:.6f} "
             "(registered {:.5f}/{:.5f}/{:.5f}/{:.5f})".format(
                 levm[0], levm[1], levm[2], levm[3], *REG_LEVELS))
    for i in range(3):
        dev = rom[i] - REG_RUNGS[i]
        verdict = "match" if abs(dev) <= REG_TOL_PT else "DEVIATION"
        V.append("  rung{}: computed {:.2f}% vs registered {:.1f}% -> {} "
                 "(dev {:+.2f}pt)".format(i + 1, rom[i], REG_RUNGS[i], verdict, dev))
    V.append("  caveat: per-seed mean-of-ratios aggregation gives "
             "{:.2f}/{:.2f}/{:.2f} (aggregation-sensitive on late rungs; "
             "registered caliber = ratio-of-means, which is what is compared here).".format(
                 psr[0][0], psr[1][0], psr[2][0]))
    V.append("")
    V.append("H-C3 verdict line: pooled Shapley order = {} (v=util, mean over {} cells, "
             "30 paired seeds) vs registered order channel > weight > transform "
             "(C > W > T) -> {}".format(
                 " > ".join(pooled_order), len(cells),
                 "CONSISTENT" if pooled_order == REG_ORDER else "NOT CONSISTENT"))
    V.append("  per-cell strict C > W > T: {}/{} cells".format(n_cells_strict, len(cells)))
    for lab in ("C", "W", "T"):
        V.append("  pooled phi_{} (util) = {:.6f} +/- {:.6f} "
                 "(staleness scale: {:.6f} +/- {:.6f})".format(
                     lab, pooled[lab][0], pooled[lab][1],
                     -pooled[lab][0], pooled[lab][1]))
    V.append("")
    V.append("口径: v=util primary; staleness=1-util consistent table in "
             "shapley_table.md (phi^stal = -phi^util exactly). Ladder rungs on "
             "staleness (manuscript caliber).")
    V.append("Files: factorial.jsonl ({} rows), shapley_table.md, six_orders.txt, "
             "verdict_c3.txt, gate_g.json, run_c3.log".format(
                 sum(1 for l in open(C3_JL) if l.strip())))
    with open(os.path.join(OUT_DIR, "verdict_c3.txt"), "w") as f:
        f.write("\n".join(V) + "\n")
    print("[analyze] verdict_c3.txt written ({:.0f}s total)".format(
        time.time() - t_start), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "gates", "run", "analyze"])
    args = ap.parse_args()
    if args.stage in ("all", "gates"):
        stage_gates()
    if args.stage in ("all", "run"):
        stage_run()
    if args.stage in ("all", "analyze"):
        stage_analyze()
    print("[done] stage={} OK".format(args.stage), flush=True)


if __name__ == "__main__":
    main()
