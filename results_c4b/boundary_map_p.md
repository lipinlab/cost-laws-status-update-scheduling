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
    [R1b] replay 3840 rows (960 cells x 4 arms), mismatches=0

## Recovery vs L (recovery% of the A4-A1 gap; stat = single-regime stationary runs, same seeds)

| world | A1 oracle-p | A2 ema l=.95 | A2 ema l=.90 | A2 ema l=.99 | A2 ema l=.999 | A3 hmm-frozen | A4 age-blind |
|---|---|---|---|---|---|---|---|
| L=100 | 100.00 | 60.63 | 62.54 | 55.26 | 37.08 | 61.54 | 0.00 |
| L=500 | 100.00 | 60.44 | 62.37 | 55.43 | 37.23 | 61.41 | 0.00 |
| L=2000 | 100.00 | 60.46 | 62.12 | 55.31 | 37.91 | 61.63 | 0.00 |
| L=10000 | 100.00 | 60.63 | 62.24 | 55.13 | 38.92 | 61.62 | 0.00 |
| stat A (no drift) | 100.00 | 54.56 | 56.31 | 51.31 | 45.38 | 59.62 | 0.00 |
| stat B (no drift) | 100.00 | 80.65 | 81.78 | 69.34 | 20.43 | 83.90 | 0.00 |

## Util loss% vs A1 (paired per seed)

| world | A1 oracle-p | A2 ema l=.95 | A2 ema l=.90 | A2 ema l=.99 | A2 ema l=.999 | A3 hmm-frozen | A4 age-blind |
|---|---|---|---|---|---|---|---|
| L=100 | 0.00 | 0.23 | 0.22 | 0.26 | 0.36 | 0.22 | 0.63 |
| L=500 | 0.00 | 0.23 | 0.22 | 0.26 | 0.37 | 0.23 | 0.64 |
| L=2000 | 0.00 | 0.23 | 0.22 | 0.26 | 0.37 | 0.23 | 0.64 |
| L=10000 | 0.00 | 0.23 | 0.22 | 0.26 | 0.36 | 0.23 | 0.64 |
| stat A | 0.00 | 0.41 | 0.39 | 0.44 | 0.49 | 0.36 | 0.96 |
| stat B | 0.00 | 0.05 | 0.05 | 0.09 | 0.22 | 0.04 | 0.32 |

## cut% vs A4 (staleness cut; A1 cut = the denominator)

| world | A1 oracle-p | A2 ema l=.95 | A2 ema l=.90 | A2 ema l=.99 | A2 ema l=.999 | A3 hmm-frozen | A4 age-blind |
|---|---|---|---|---|---|---|---|
| L=100 | 35.04 | 21.24 | 21.91 | 19.36 | 12.99 | 21.56 | 0.00 |
| L=500 | 35.36 | 21.37 | 22.05 | 19.60 | 13.17 | 21.72 | 0.00 |
| L=2000 | 35.50 | 21.46 | 22.05 | 19.63 | 13.46 | 21.88 | 0.00 |
| L=10000 | 35.46 | 21.50 | 22.07 | 19.55 | 13.80 | 21.85 | 0.00 |
| stat A | 44.53 | 24.30 | 25.08 | 22.85 | 20.21 | 26.55 | 0.00 |
| stat B | 21.43 | 17.28 | 17.52 | 14.86 | 4.38 | 17.98 | 0.00 |

## Boundary L* (recovery drop vs stationary >5 points; failing side = smaller L)

Two stationary references. (i) mix-limit = stationary-segment-mixture limit: ratio of mixed cuts over stat A/B (the attainable no-tracking-cost limit of the drift world). (ii) mean-of-ratios = mean(stat A recovery, stat B recovery): NOT attainable by any tracker, because recovery is a ratio and the A4-A1 gap shifts across regimes (ratio nonlinearity) -- its gap to drift recovery is a level offset present even at L=10000, not a tracking loss. The L* verdict uses the mix-limit reference.

| arm | rec stat A | rec stat B | ref mean-of-ratios | ref mix-limit | worst drift rec | max drift cost (pts) | L* (mix-limit) | L* (mean-of-ratios) |
|---|---|---|---|---|---|---|---|---|
| A1 oracle-p | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | <=100 (holds at smallest dwell) | <=100 (holds at smallest dwell) |
| A2 ema l=.95 | 54.56 | 80.65 | 67.61 | 63.04 | 60.44 | 2.60 | <=100 (holds at smallest dwell) | never in scan (drop>5pt at all L) |
| A2 ema l=.90 | 56.31 | 81.78 | 69.05 | 64.59 | 62.12 | 2.46 | <=100 (holds at smallest dwell) | never in scan (drop>5pt at all L) |
| A2 ema l=.99 | 51.31 | 69.34 | 60.33 | 57.17 | 55.13 | 2.04 | <=100 (holds at smallest dwell) | never in scan (drop>5pt at all L) |
| A2 ema l=.999 | 45.38 | 20.43 | 32.91 | 37.28 | 37.08 | 0.19 | <=100 (holds at smallest dwell) | <=100 (holds at smallest dwell) |
| A3 hmm-frozen | 59.62 | 83.90 | 71.76 | 67.51 | 61.41 | 6.10 | never in scan (drop>5pt at all L) | never in scan (drop>5pt at all L) |
| A4 age-blind | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | <=100 (holds at smallest dwell) | <=100 (holds at smallest dwell) |

## Drift tracking cost vs L (mix-limit reference minus recovery(L), points; >5 = boundary crossed)

| world | A1 oracle-p | A2 ema l=.95 | A2 ema l=.90 | A2 ema l=.99 | A2 ema l=.999 | A3 hmm-frozen | A4 age-blind |
|---|---|---|---|---|---|---|---|
| L=100 | 0.00 | 2.41 | 2.04 | 1.91 | 0.19 | 5.97 | 0.00 |
| L=500 | 0.00 | 2.60 | 2.22 | 1.74 | 0.05 | 6.10 | 0.00 |
| L=2000 | 0.00 | 2.58 | 2.46 | 1.87 | -0.63 | 5.88 | 0.00 |
| L=10000 | 0.00 | 2.41 | 2.34 | 2.04 | -1.64 | 5.89 | 0.00 |

## Tracking lag after regime switches (ticks; pooled over switches and seeds; cens = censored at the next switch; medians over uncensored switches only, so differing censoring can invert the lag50/lag90 order). A3 rows: threshold crossings of a stale-model output, NOT tracking evidence (its cens fractions are the honest measure)

| arm | L | lag50 med | lag90 med | cens50% | cens90% | switches |
|---|---|---|---|---|---|---|
| A2 ema l=.95 | 100 | 81 | 53 | 72.4 | 98.9 | 11970 |
| A2 ema l=.95 | 500 | 172 | 328 | 0.2 | 54.5 | 2370 |
| A2 ema l=.95 | 2000 | 210 | 607 | 0.0 | 15.3 | 570 |
| A2 ema l=.95 | 10000 | 207 | 931 | 0.0 | 0.0 | 90 |
| A2 ema l=.90 | 100 | 74 | 79 | 37.4 | 98.9 | 11970 |
| A2 ema l=.90 | 500 | 104 | 311 | 0.0 | 51.8 | 2370 |
| A2 ema l=.90 | 2000 | 121 | 665 | 0.0 | 0.0 | 570 |
| A2 ema l=.90 | 10000 | 122 | 838 | 0.0 | 0.0 | 90 |
| A2 ema l=.99 | 100 | 59 | 56 | 97.1 | 98.7 | 11970 |
| A2 ema l=.99 | 500 | 278 | 314 | 53.7 | 89.7 | 2370 |
| A2 ema l=.99 | 2000 | 455 | 920 | 3.7 | 49.6 | 570 |
| A2 ema l=.99 | 10000 | 638 | 1620 | 0.0 | 32.2 | 90 |
| A2 ema l=.999 | 100 | 40 | 53 | 99.9 | 99.9 | 11970 |
| A2 ema l=.999 | 500 | 62 | 119 | 99.7 | 99.7 | 2370 |
| A2 ema l=.999 | 2000 | 128 | 240 | 98.2 | 98.2 | 570 |
| A2 ema l=.999 | 10000 | 449 | 861 | 81.1 | 81.1 | 90 |
| A3 hmm-frozen | 100 | 5 | 29 | 51.7 | 53.9 | 11970 |
| A3 hmm-frozen | 500 | 21 | 494 | 54.3 | 63.9 | 2370 |
| A3 hmm-frozen | 2000 | 1775 | 1996 | 57.4 | 67.4 | 570 |
| A3 hmm-frozen | 10000 | 9996 | 9997 | 70.0 | 78.9 | 90 |

## EMA bandwidth sensitivity (lambda = forgetting factor; memory ~ 1/(1-lambda) attempts per source, ~10 ticks per attempt at beta=0.1)

| lambda | recovery stat ref | rec L=100 | rec L=500 | rec L=2000 | rec L=10000 | lag50 L=100 | lag50 L=500 | lag50 L=2000 | lag50 L=10000 | L* |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.950 | 67.61 | 60.63 | 60.44 | 60.46 | 60.63 | 81 | 172 | 210 | 207 | L* > 10000 |
| 0.900 | 69.05 | 62.54 | 62.37 | 62.12 | 62.24 | 74 | 104 | 121 | 122 | L* > 10000 |
| 0.990 | 60.33 | 55.26 | 55.43 | 55.31 | 55.13 | 59 | 278 | 455 | 638 | L* > 10000 |
| 0.999 | 32.91 | 37.08 | 37.23 | 37.91 | 38.92 | 40 | 62 | 128 | 449 | L* <= 100 |

## A3 hmm-frozen recovery by opening regime (stale-fit asymmetry)

| L | frozen=A (true=B half) | frozen=B (true=A half) |
|---|---|---|
| 100 | 54.47 | 53.46 |
| 500 | 54.46 | 53.42 |
| 2000 | 54.59 | 53.46 |
| 10000 | 54.72 | 53.64 |

## H-C4b verdict

- 跟踪边界在哪: ema-belief(l=.95) recovery drift L=100/500/2000/10000 = 60.6/60.4/60.5/60.6 vs 平稳段混合极限 63.0 (均值比 ref 67.6 因口径比值非线性不可达, 见 md 注); 漂移代价 max 2.6 点 < 5 点 → L* <= 100: 跟踪边界在扫描驻留范围之外 (recovery 对 L 平坦), 随 L 恶化的只有检测滞后/截断率 (L=100 时 cens90 ~99%, 见滞后表)
- EMA 带宽极限: lambda=0.9/0.95/0.99/0.999 (记忆 10/20/100/1000 attempts ~ 100/200/1000/10000 ticks/源) recovery 最坏格 = 62.1/60.4/55.1/37.1; 带宽上限卡在 GE 微观态驻留 (好/坏 run 10/5 (A)、22/1.4 (B) tick) 而非 regime 驻留: lambda=.999 过平滑抹掉状态信号 (stat B recovery 20.4); 甜点区 lambda in {0.9, 0.95}
- 冻结速率臂何时崩: A3 hmm-frozen recovery = 61.5/61.4/61.6/61.6 vs 平稳段混合极限 67.5 → 漂移代价 6.0/6.1/5.9/5.9 点: 所有 L 全部 >5 点且对 L 不敏感——不是随驻留崩, 是过期拟合恒定付 ~6 点 (错 regime 半程常驻); 按开局 regime 分列见 A3 表 (两侧差约 1 点, 方向不对称弱); A3 的滞后数=旧模型输出过阈值非跟踪语义, 以其截断率为准
