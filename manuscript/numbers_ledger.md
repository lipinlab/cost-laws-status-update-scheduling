# numbers_ledger.md - number registry (value | source | context)
# Row-type registration lines extracted from the companion number ledger (not shipped).
# Narrative, errata, and internal annotation sections of the original are omitted.
-2.8e-5 | results_v3/analysis/verdicts_v3.md | sigma=0 ΔUtil（权重变换偏移）
13/240 | results_v3/analysis/verdicts_v3.md | sigma=0 wins
+3.3e-5 | results_v3/analysis/verdicts_v3.md | sigma=0.3 ΔUtil
162/240 | results_v3/analysis/verdicts_v3.md | sigma=0.3 wins
+2.66e-4 | results_v3/analysis/verdicts_v3.md | sigma=0.6 ΔUtil
210/240 | results_v3/analysis/verdicts_v3.md | sigma=0.6 wins
+7.21e-4 | results_v3/analysis/verdicts_v3.md | sigma=0.9 ΔUtil
227/240 | results_v3/analysis/verdicts_v3.md | sigma=0.9 wins
n=480 | exp/results_con/analysis.txt (C1) | 每 lambda 配对 run 数（gamma=0）
0.00e+00 | exp/results_con/analysis.txt (C1) | mean|dU| 与 max|dU|（fieldw vs decay_age，gamma=0）
True | exp/results_con/analysis.txt (C1) | gamma=0 两 lambda cell 逐位一致
0 win / 3 loss / 13 overlap (of 16) | exp/results_con/analysis.txt (C2) | gamma=2, lambda=0.999 cell 划分
+1.2e-4 ... +2.0e-4 | exp/results_con/analysis.txt (C3) | transform+d_knowledge 份额（g=0:+1.2e-4; g=1:+2.0e-4; g=2:+1.2e-4）
0 | exp/results_con/analysis.txt (C2/C3) | consolidation_info 份额（各 gamma/lambda 均 ~0）
3.086e-5 | exp/results_inj/analysis.txt (I4) | eta=0 readout divergence
2.330e-3 | exp/results_inj/analysis.txt (I4) | eta=0.05 divergence
3.008e-3 | exp/results_inj/analysis.txt (I4) | eta=0.1 divergence
3.558e-3 | exp/results_inj/analysis.txt (I4) | eta=0.2 divergence
0.9746 | exp/results_inj/analysis.txt (I4) | eta=0 top-k overlap
0.1855 | exp/results_inj/analysis.txt (I4) | eta=0.05 top-k overlap
0.1691 | exp/results_inj/analysis.txt (I4) | eta=0.1 top-k overlap
0.1611 | exp/results_inj/analysis.txt (I4) | eta=0.2 top-k overlap
-9.2e-7 | exp/results_inj/analysis.txt (I3) | eta=0 cross-source share（mean dU）
+3.97e-6 | exp/results_inj/analysis.txt (I3) | eta=0.05 cross-source share
+2.24e-7 | exp/results_inj/analysis.txt (I3) | eta=0.1 cross-source share
-1.79e-6 | exp/results_inj/analysis.txt (I3) | eta=0.2 cross-source share
+2.914e-4 | exp/results_inj/analysis.txt (I5) | eta=0 transform+d 份额
+1.521e-4 | exp/results_inj/analysis.txt (I5) | eta=0.05 transform+d 份额
+1.062e-4 | exp/results_inj/analysis.txt (I5) | eta=0.1 transform+d 份额
+6.856e-5 | exp/results_inj/analysis.txt (I5) | eta=0.2 transform+d 份额
+2.905e-4 | exp/results_inj/analysis.txt (I5) | eta=0 total gain
+1.561e-4 | exp/results_inj/analysis.txt (I5) | eta=0.05 total gain
+1.064e-4 | exp/results_inj/analysis.txt (I5) | eta=0.1 total gain
+6.677e-5 | exp/results_inj/analysis.txt (I5) | eta=0.2 total gain（2.9e-4→6.7e-5 缩水即此两点）
-8.2e-7 | exp/results_assoc/analysis.txt (R3) | beta_assoc=1.0 mean dU（ba=0 为 -9.2e-7，无剂量响应）
True | exp/results_assoc/analysis.txt (R1) | beta_assoc=0 逐位复现 round 1
36.12M (36,120,000) | exp/results_v3/whittle_meta.json (states) | arm-state subsidy 扫描总数
5,760 | MANIFEST.md (run manifest inlined 2026-12-13) | scheduler_v3（主格）
7,200 | MANIFEST.md (run manifest inlined 2026-12-13) | scheduler_ab_v2（iid 一致性）
8,640 | MANIFEST.md (run manifest inlined 2026-12-13); PREREG_20261122B（96 cell x 30 x 3） | consolidation v4（round1）
4,320 | MANIFEST.md (run manifest inlined 2026-12-13); PREREG_20261122D | assoc v5（round2，弱操纵注明）
5,760 | MANIFEST.md (run manifest inlined 2026-12-13) | inject v6（round3）
960 | MANIFEST.md (run manifest inlined 2026-12-13) | whittle_ext + joint_dp oracles
1,920 | MANIFEST.md (run manifest inlined 2026-12-13) | scheduler_v3_drl（学习对照）
34,560 | MANIFEST.md (run manifest inlined 2026-12-13) | 合计（5760+7200+8640+4320+5760+960+1920，派生核对一致）
42.5 | exp/results_real/realtrace_v3_13w.txt | 13w empirical composed cut
52.2 | exp/results_real/realtrace_v2.txt | w1 fitdist composed cut
1.05e-3 | exp/results_real/realtrace_v2.txt | w1 empirical sigma=0.9 paired gain
-8.3e-6, 1.7e-5 | exp/results_real/realtrace_v3_13w.txt | 13w empirical sigma=0.3 gain ±se
-2.3e-5 | exp/results_real/realtrace_v3_13w.txt | 13w fitge sigma=0 gain
-1.15e-4 | exp/results_real/realtrace_v3_13w.txt | 13w empirical sigma=0 gain
16.9, 22.6 | exp/results_real/realtrace_v3_13w.txt | 13w empirical ladder steps ch/w
0.132, 0.110, 0.162 | exp/results_real/realtrace_weekly_fits.txt | pooled P_GB + IQR
0.112, 0.163 | exp/results_real/realtrace_weekly_fits.txt | pooled P_BG IQR
0.135 | 派生（round of 0.1346）| pooled P_BG
2.5 | 派生（round of 2.54, 2.59 std/mean）| dwell std/mean vs geometric
2016, 144 | exp/results_real/realtrace_v1.txt | X01 shape / demand block
13 | exp/results_real/realtrace_weekly_fits.txt | weeks pooled
0.1, 0.2 | exp/scheduler_v3.py | GE 状态转移率 P_GB/P_BG
0.3, 0.6, 0.9, 50, 200, 0.1, 0.2 | exp/results_real/runs_v8_13w/scheduler_v8_fitge.jsonl | 真实信道臂网格因子
4981485 | exp/data_mawi/loss_stats_v2_20100101.txt | TCP data segments (MAWI)
1716 | exp/data_mawi/loss_stats_v3_20100101.txt | flows with both runs
0.0192, 0.00935, 0.0647 | exp/data_mawi/loss_stats_v3_20100101.txt | P(clean->loss) median + IQR
0.597, 0.338, 1.0 | exp/data_mawi/loss_stats_v3_20100101.txt | P(loss->clean) median + IQR
52 | 派生（round of 1/0.0192）| good dwell packets
1.7 | 派生（round of 1/0.597）| bad dwell packets
32.2, 31.0, 33.6 | exp/results_real/pkt_verdict_20261124.txt | composed cut overall + by sigma
-4.61e-5, 1.82e-5, 2.38e-4, 6.61e-4 | exp/results_real/pkt_verdict_20261124.txt | transform marginal sigma 0/0.3/0.6/0.9
2.8, 21.4, 2.9, 27.1 | exp/results_real/pkt_verdict_20261124.txt | ladder steps pkt-level
94.1, 87.8, 71.2, 67.7, 68.5, 65.5 | exp/results_infer/infer_verdict_20261125.txt | recovery pct by arm/set
28.3 | exp/results_infer/infer_verdict_20261125.txt | emd_ema cut pkt
1.88, 1.94, 0.53 | exp/results_infer/infer_verdict_20261125.txt | hmm-mis delta points
0.1475, 0.1089 | exp/results_infer/infer_verdict_20261125.txt | hmm_mis brier vs prior base (syn t1)
-384.41, -532.6, 0.3561 | exp/results_infer/infer_verdict_20261125.txt | emd collapse cut + brier
0.95 | exp/scheduler_v9_infer.py | EMD_LAMBDA
2, 0.5 | exp/PREREG_20261124_infer.md | mismatch rate multipliers
0.99, 0.01 | exp/PREREG_20261124_infer.md | prior-collapse estimate extremes
0.986, 0.427 | exp/results_real/r3_fit_luowei_20261125.txt | blind-fitted severity good/bad
0.0069 | exp/results_real/r3_fit_luowei_20261125.txt | EM cross-check dp_good
32.1 | exp/results_real/r3_arm1_verdict_20261125.txt | arm1 cut uniform fitted
32.9 | exp/results_real/r3_arm2_verdict_20261125.txt | arm2 cut per-source het
27.1 | exp/results_infer/tc_verdict_20261125.txt | fully-blind triple cut
1.1 | exp/results_infer/tc_verdict_20261125.txt | chain-vs-direct gap pt
32.06 | exp/results_infer/tc_verdict_20261125.txt | oracle cross-check on fitted
-107.96 | exp/results_infer/tc_verdict_20261125.txt | plain EMD collapse on fitted
90.7 | exp/results_infer/tc_verdict_20261125.txt | HMM recovery fitted
84.4 | exp/results_infer/tc_verdict_20261125.txt | aggregate recovery ema fitted
0.03014 | results_v3/analysis/verdicts_v3.md | ladder aoi_blind staleness
0.02148 | results_v3/analysis/verdicts_v3.md | ladder aoi_ca
0.01664 | results_v3/analysis/verdicts_v3.md | ladder waoi_ca
0.01577 | results_v3/analysis/verdicts_v3.md | ladder fieldw_ca
-0.00866 | results_v3/analysis/ladder_derived_20261126.txt | channel rung abs
-0.00484 | results_v3/analysis/ladder_derived_20261126.txt | weighting rung abs
-0.00087 | results_v3/analysis/ladder_derived_20261126.txt | transform rung abs
-0.01437 | results_v3/analysis/ladder_derived_20261126.txt | total abs
28.7 | results_v3/analysis/ladder_derived_20261126.txt | channel step pct
22.5 | results_v3/analysis/ladder_derived_20261126.txt | weighting step pct
5.2 | results_v3/analysis/ladder_derived_20261126.txt | transform step pct
47.7 | results_v3/analysis/ladder_derived_20261126.txt | cell ratio total cut
0.5232 | results_v3/analysis/ladder_derived_20261126.txt | ladder product
-3.1e-5 | marginal_by_sigma_20261211.txt | Law 4 边际 sigma=0 稿引圆整（盲拟合 arm1，精确 -3.07e-5）
-1.4e-5 | marginal_by_sigma_20261211.txt | Law 4 边际 sigma=0.3 稿引圆整（盲拟合 arm1，精确 -1.42e-5）
+1.4e-4 | marginal_by_sigma_20261211.txt | Law 4 边际 sigma=0.6 稿引圆整（盲拟合 arm1，精确 +1.40e-4）
+4.8e-4 | marginal_by_sigma_20261211.txt | Law 4 边际 sigma=0.9 稿引圆整（盲拟合 arm1，精确 +4.83e-4）
0.7127 | results_v3/analysis/ladder_derived_20261126.txt | 表 II ch 保持率（1-28.7% 派生）
0.7747 | results_v3/analysis/ladder_derived_20261126.txt | 表 II w 保持率（1-22.5% 派生）
0.9477 | results_v3/analysis/ladder_derived_20261126.txt | 表 II transform 保持率（1-5.2% 派生）
0.08 | results_v3/analysis/ladder_derived_20261126.txt | Whittle headroom=100-99.92（Law 3 封顶句）
1e6 | exp/results_v3/drl_analysis.txt | DQN/linear 训练步 10^6（源写 1M env steps）
17,280 | exp/PREREG_20261007.md | 运行清单合计项（表 VI；PREREG: run 总数 15,840→17,280）
2026100700, 2026100729 | exp/PREREG_20261007.md | 配对种子段端点（30 seeds，源写 2026100700 .. 2026100729）
0.25 | exp/scheduler_v3.py | 合成信道严重度对 0.95/0.25（TIERS t1=(0.95,0.25) literal 同对）
10, 5 | 派生:1/P_GB=10, 1/P_BG=5（exp/scheduler_v3.py） | GE 平均 dwell 步（好/坏；源转换率 P_GB=0.1, P_BG=0.2）
-3.13e-5 | marginal_ci_arm1_20261211.txt | arm1 sigma=0 CI95 lo（seed 级 t 区间）
-3.01e-5 | marginal_ci_arm1_20261211.txt | arm1 sigma=0 CI95 hi
-5.4e-5 | marginal_ci_arm1_20261211.txt | arm1 sigma=0.3 CI95 lo
+2.6e-5 | marginal_ci_arm1_20261211.txt | arm1 sigma=0.3 CI95 hi
+0.5e-4 | marginal_ci_arm1_20261211.txt | arm1 sigma=0.6 CI95 lo
+2.3e-4 | marginal_ci_arm1_20261211.txt | arm1 sigma=0.6 CI95 hi
95 | marginal_ci_arm1_20261211.txt | CI 水平 pct
2000 | exp/scheduler_v3_drl.py EPISODES | learner 附录
500 | exp/scheduler_v3_drl.py EP_LEN | learner 附录
+3.1e-4 | marginal_ci_arm1_20261211.txt | arm1 sigma=0.9 CI95 lo
+6.6e-4 | marginal_ci_arm1_20261211.txt | arm1 sigma=0.9 CI95 hi
28.2 | PREREG_20261125_tc.md | H5-tc 链预测（跨结构 transfer）
27.06 | PREREG_20261125_tc.md | H5-tc 部署直测
1.1 | PREREG_20261125_tc.md | H5-tc 残差（pt）
0.5 | PREREG_20261125_tc.md | H5-tc 冻结判据半宽（pt）
67.7 | results_infer/infer_verdict_20261125.txt | synthetic 结构 emd_ema 回补%
65.5 | results_infer/infer_verdict_20261125.txt | load-proxy 结构 emd_ema 回补%
80 | PREREG_20261124_infer.md | H_I1 synthetic 注册门
97.4 | PREREG_20261009.md | W-H2 indexability 实测（97.39%）
1e7 | results_c1/verdict_c1.txt | C1/C2b 训练预算（20000x500 步）
98.5 | results_c2/curve_c2a_64_lr3e5.json | C2a BC 热启动 val/composed（0.9754/0.9907）
0.04 | results_c2b/verdict_c2b.txt | PG 峰值距 composed（%）
0.01 | results_c4/boundary_map.md | sigma 漂移边界代价上限（%）
100 | results_c4b/verdict_c4b.txt | p 漂移边界 L* 驻留（tick）
0.5 | results_c4/boundary_map.md | 被动辨识 AUC（近似）
- 47.7 [44.0, 51.1] | results_statpack/bootstrap_cis_20261212.txt | headline ratio-of-means + paired bootstrap CI95
- 45.1 [42.4, 47.9] | results_statpack/bootstrap_cis_20261212.txt | paired-seed mean-of-ratios + CI95（per-seed 敏感性）
-28.7 [-29.1, -28.4] | results_statpack/bootstrap_cis_20261212.txt | rung channel awareness CI95
-22.5 [-28.6, -15.3] | results_statpack/bootstrap_cis_20261212.txt | rung task weighting CI95
-5.2 [-8.0, -2.7] | results_statpack/bootstrap_cis_20261212.txt | rung transform CI95
- 8.0e-4 [7.5e-4, 8.5e-4] | results_statpack/bootstrap_cis_20261212.txt | whittle staleness gap + CI95
- 0.675 | derived 32.2/47.7 | 表 IV 结构保持率重算（原 0.678=32.2/47.5 superseded）
- 45.9 [43.7, 48.0] | results_statpack/bootstrap_cis_20261212.txt | batch G main N=50
- 54.3 [52.8, 55.8] | results_statpack/bootstrap_cis_20261212.txt | batch G main N=200
- 48.2 [48.1, 48.2] | results_statpack/bootstrap_cis_20261212.txt | batch G main sigma=0
- 48.8 [48.1, 49.5] | results_statpack/bootstrap_cis_20261212.txt | batch G main sigma=0.3
- 50.4 [48.9, 51.8] | results_statpack/bootstrap_cis_20261212.txt | batch G main sigma=0.6
- 51.6 [49.7, 53.2] | results_statpack/bootstrap_cis_20261212.txt | batch G main sigma=0.9
- 52.6 [51.2, 53.8] | results_statpack/bootstrap_cis_20261212.txt | batch G main beta=0.1
- 45.7 [44.6, 46.7] | results_statpack/bootstrap_cis_20261212.txt | batch G main beta=0.2
- 48.6 [47.2, 49.8] | results_statpack/bootstrap_cis_20261212.txt | batch G main tier t1
- 51.3 [50.1, 52.4] | results_statpack/bootstrap_cis_20261212.txt | batch G main tier t2
- 43.8 | results_statpack/bootstrap_cis_20261212.txt | batch G interaction sigma=0 N=50
- 52.6 | results_statpack/bootstrap_cis_20261212.txt | batch G interaction sigma=0 N=200
- 44.4 | results_statpack/bootstrap_cis_20261212.txt | batch G interaction sigma=0.3 N=50
- 53.3 | results_statpack/bootstrap_cis_20261212.txt | batch G interaction sigma=0.3 N=200
- 46.0 | results_statpack/bootstrap_cis_20261212.txt | batch G interaction sigma=0.6 N=50
- 54.7 | results_statpack/bootstrap_cis_20261212.txt | batch G interaction sigma=0.6 N=200
- 55.5 | results_statpack/bootstrap_cis_20261212.txt | batch G interaction sigma=0.9 N=200
- 6.9 | derived 52.6-45.7 | beta 主效应差点差
- 10000 | results_statpack/bootstrap_cis_20261212.txt | bootstrap 重采样次数
- 95 | results_statpack/bootstrap_cis_20261212.txt | 置信水平（源文含 CI95）
- 2.6 | derived 47.7-45.1 | 两估计量差（修正旧句 0.2 残留）
3.58, 10.16 | results_statpack/review_round2_20261212.txt | saving CI95 N=50 (补录 2026-12-13)
6.07, 9.51 | results_statpack/review_round2_20261212.txt | saving CI95 N=200 (补录 2026-12-13)
- 7.3 | results_stoch/analysis_20261212_v2.txt | F2 s=1.0 知识缺口 pts nominal vs true (7.29) (补录 2026-12-13)
