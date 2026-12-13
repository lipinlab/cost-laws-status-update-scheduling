# C4b boundary map -- channel-drift (p side) tracking boundary

Task: PREREG_C_20261212.md C4 p-side extension (2026-12-12). World: piecewise-constant GE, regimes A (synthetic: p_gb=0.1/p_bg=0.2/p_g=0.95/p_b=0.25) and B (packet fitted r3_fit_luowei_20261125.txt: 0.04545/0.7193/0.98579/0.42690, verified at startup). Segments alternate A/B, dwell L in {100,500,2000,10000}, T=40000, 30 paired seeds (common random numbers across arms and L), N=50, beta=0.1, sigma=0.6 (p-side only; H/w fixed).

Arms: A1 oracle-p (true per-tick p), A2 ema-belief (v9 fieldw_emd_ema logic, lambda=0.95 original + sweep {0.9,0.99,0.999}), A3 hmm-frozen (v9 fieldw_hmm filter, rates AND emissions frozen at the opening regime = stale fit), A4 age-blind (score=age, the recovery anchor of the 87.8/94.1 caliber).

Recovery caliber (identical to infer_verdict_20261125.txt): per-cell cut = (stale_A4 - stale_arm)/stale_A4*100 over cells; recovery = cut_arm/cut_A1*100 (the (A4-arm)/(A4-A1) form, staleness base, ratio of mean cuts). Stationary reproduction gate R1a on the source file: 87.80 / 94.14 vs displayed 87.8 / 94.1.

## Gates

    G1 borrowed v3_drl.pairing_gates: PASS
        [gates] OK: jsonl reproduction + eval_loop accounting bitwise
    G2 bitwise loop gates: PASS (run_policy aoi_blind/fieldw_ca + run_policy_infer emd_ema/hmm)
    [R1a] cut% (per-cell staleness cut vs aoi_blind, 960 cells):
          aoi_blind        cut=  0.0000  recovery=  0.0000
          fieldw_ca        cut= 32.1848  recovery=100.0000
          fieldw_emd       cut=-384.4139  recovery=-1194.3969
          fieldw_emd_ema   cut= 28.2592  recovery= 87.8030
          fieldw_hmm       cut= 30.2996  recovery= 94.1425
          fieldw_hmm_mis   cut= 29.7663  recovery= 92.4856
    [R1a] OK: emd_ema=87.8030 -> 87.8, hmm=94.1425 -> 94.1 (displayed-precision match, deviations shown above)
    [R1b] replay 96 rows (24 cells x 4 arms), mismatches=0

## Recovery vs L (recovery% of the A4-A1 gap; stat = single-regime stationary runs, same seeds)

| world | A1 oracle-p | A2 ema l=.95 | A2 ema l=.90 | A2 ema l=.99 | A2 ema l=.999 | A3 hmm-frozen | A4 age-blind |
|---|---|---|---|---|---|---|---|
| L=100 | 100.00 | 69.27 | 71.55 | 57.08 | 60.93 | 74.28 | 0.00 |
| L=500 | 100.00 | 68.57 | 72.90 | 57.18 | 61.68 | 73.93 | 0.00 |
| stat A (no drift) | 100.00 | 64.55 | 65.57 | 57.37 | 59.59 | 69.77 | 0.00 |
| stat B (no drift) | 100.00 | 75.07 | 82.15 | 54.11 | 64.26 | 91.65 | 0.00 |

## Util loss% vs A1 (paired per seed)

| world | A1 oracle-p | A2 ema l=.95 | A2 ema l=.90 | A2 ema l=.99 | A2 ema l=.999 | A3 hmm-frozen | A4 age-blind |
|---|---|---|---|---|---|---|---|
| L=100 | 0.00 | 0.27 | 0.25 | 0.38 | 0.35 | 0.22 | 1.01 |
| L=500 | 0.00 | 0.27 | 0.24 | 0.38 | 0.34 | 0.23 | 1.01 |
| stat A | 0.00 | 0.42 | 0.41 | 0.52 | 0.49 | 0.36 | 1.39 |
| stat B | 0.00 | 0.13 | 0.09 | 0.25 | 0.20 | 0.04 | 0.63 |

## cut% vs A4 (staleness cut; A1 cut = the denominator)

| world | A1 oracle-p | A2 ema l=.95 | A2 ema l=.90 | A2 ema l=.99 | A2 ema l=.999 | A3 hmm-frozen | A4 age-blind |
|---|---|---|---|---|---|---|---|
| L=100 | 44.44 | 30.78 | 31.79 | 25.36 | 27.07 | 33.01 | 0.00 |
| L=500 | 44.34 | 30.41 | 32.32 | 25.35 | 27.35 | 32.78 | 0.00 |
| stat A | 51.36 | 33.15 | 33.68 | 29.46 | 30.61 | 35.83 | 0.00 |
| stat B | 33.60 | 25.22 | 27.60 | 18.18 | 21.59 | 30.79 | 0.00 |

## Boundary L* (recovery holds within 5 points of stationary mean(stat A, stat B); failing side = smaller L)

| arm | recovery stat A | recovery stat B | stat ref | worst drift recovery | L* |
|---|---|---|---|---|---|
| A1 oracle-p | 100.00 | 100.00 | 100.00 | 100.00 | L* <= 100 (holds at the smallest scanned dwell) |
| A2 ema l=.95 | 64.55 | 75.07 | 69.81 | 68.57 | L* <= 100 (holds at the smallest scanned dwell) |
| A2 ema l=.90 | 65.57 | 82.15 | 73.86 | 71.55 | L* <= 100 (holds at the smallest scanned dwell) |
| A2 ema l=.99 | 57.37 | 54.11 | 55.74 | 57.08 | L* <= 100 (holds at the smallest scanned dwell) |
| A2 ema l=.999 | 59.59 | 64.26 | 61.93 | 60.93 | L* <= 100 (holds at the smallest scanned dwell) |
| A3 hmm-frozen | 69.77 | 91.65 | 80.71 | 73.93 | L* > 10000 (never holds) |
| A4 age-blind | 0.00 | 0.00 | 0.00 | 0.00 | L* <= 100 (holds at the smallest scanned dwell) |

## Tracking lag after regime switches (ticks; pooled over switches and seeds; cens = censored at the next switch)

| arm | L | lag50 med | lag90 med | cens50% | cens90% | switches |
|---|---|---|---|---|---|---|
| A2 ema l=.95 | 100 | 70 | 44 | 73.1 | 94.9 | 78 |
| A2 ema l=.95 | 500 | 152 | 217 | 7.1 | 50.0 | 14 |
| A2 ema l=.90 | 100 | 68 | 61 | 59.0 | 91.0 | 78 |
| A2 ema l=.90 | 500 | 120 | 358 | 0.0 | 50.0 | 14 |
| A2 ema l=.99 | 100 | n/a | n/a | 100.0 | 100.0 | 78 |
| A2 ema l=.99 | 500 | 11 | 23 | 92.9 | 92.9 | 14 |
| A2 ema l=.999 | 100 | n/a | n/a | 100.0 | 100.0 | 78 |
| A2 ema l=.999 | 500 | n/a | n/a | 100.0 | 100.0 | 14 |
| A3 hmm-frozen | 100 | 6 | 27 | 52.6 | 55.1 | 78 |
| A3 hmm-frozen | 500 | 58 | 444 | 57.1 | 57.1 | 14 |

## EMA bandwidth sensitivity (lambda = forgetting factor; memory ~ 1/(1-lambda) attempts per source, ~10 ticks per attempt at beta=0.1)

| lambda | recovery stat ref | rec L=100 | rec L=500 | lag50 L=100 | lag50 L=500 | L* |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.950 | 69.81 | 69.27 | 68.57 | 70 | 152 | L* <= 100 |
| 0.900 | 73.86 | 71.55 | 72.90 | 68 | 120 | L* <= 100 |
| 0.990 | 55.74 | 57.08 | 57.18 | n/a | 11 | L* <= 100 |
| 0.999 | 61.93 | 60.93 | 61.68 | n/a | n/a | L* <= 100 |

## A3 hmm-frozen recovery by opening regime (stale-fit asymmetry)

| L | frozen=A (true=B half) | frozen=B (true=A half) |
|---|---|---|
| 100 | 70.69 | 49.05 |
| 500 | 70.72 | 49.25 |

## H-C4b verdict

- 跟踪边界在哪: ema-belief(l=.95) recovery drift L=100/500/2000/10000 = 69.3/68.6 vs 平稳参考 69.8; L* (掉超 5 点的驻留尺度) = 见 L* 表; 最坏格 drift_L500 recovery 68.6
- EMA 带宽极限: lambda=0.9/0.95/0.99/0.999 (记忆 10/20/100/1000 attempts ~ 100/200/1000/10000 ticks/源) recovery 最坏格 = 71.5/68.6/57.1/60.9; 滞后与带宽关系见 bandwidth 表
- 冻结速率臂何时崩: A3 hmm-frozen recovery = 74.3/73.9 vs 平稳参考 80.7; 按开局 regime 分列见 A3 表 (过期拟合的方向性不对称); cens90 (90% 收敛被下一次切换截断) 见滞后表
