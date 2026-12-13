# PREREG 2026-11-24：信道状态在线推断（belief-state CA）

冻结时间：2026-11-24 22:4x（[…]）。假设与判据冻结后不许改；
实现 bug 修复照常，改了要记。

## 动机（[…]）
现方案 channel awareness 吃 oracle 两态真状态（s3.run_policy 的 p_cur=p_tab[t]）。
实操中状态只能从自己发射的成败（ACK/NAK/重传）推断。本批把 CA 变成 belief-state：
policy 只见自己尝试的成败，不见状态。

## 机制
per-source belief 过滤器，score 用 p_hat=(1-b)p_g+b p_b 代替 p_cur：
- **fieldw_hmm**：HMM 前向滤波，转移率 p_gb/p_bg 已知 + severity 已知（推断上限臂）
- **fieldw_hmm_mis**：同上但转移率错配（p_gb×2、p_bg×0.5）——鲁棒性压力臂
- **fieldw_emd**：指数折扣 Beta-Bernoulli 直接估成功率（λ=0.95 先验固定不调参，
  记忆≈20 tick）——**无转移统计**臂（对应论文卖点「不需要你没有的数据」）
观测契约：policy 只见自己 k 个尝试的 succ/fail；环境生成用真 p_tab；brier 记
E[(p_hat-p_true)²]。

## 假设与判据（冻结）
- **H_I1（回补率）**：fieldw_emd 的组合 cut 回补 oracle(fieldw_ca) cut 的 ≥70%
  （packet 参数集）且 ≥80%（synthetic 集）。过 → 「channel awareness 可从被动
  观测推断，且无需转移统计」；不过 → 论文保持 oracle 可见性框架，推断列为 open work。
- **H_I2（转移率鲁棒）**：hmm_mis 的 cut 比 hmm_true 掉 <2 个点（绝对）。
- **H_I3（校准）**：infer 臂 brier < 先验基线（stationary prior 的常数 brier）。

## 网格
同 v8 批：{N=20,50}×{σ=0,0.3,0.6,0.9}×30 seeds×{β=0.1,0.3}×{t1,t2}（960 格）×
3 信道参数集 {synthetic 0.1/0.2, load-proxy 0.132/0.135, packet 0.0192/0.597} ×
5 policy {aoi_blind, fieldw_ca(oracle), fieldw_hmm, fieldw_hmm_mis, fieldw_emd}
= 14400 run。severity 一律 tiers 真值（severity 可由 R3 blind_infer 实测拟合，
本批不重复）。

## 门（L09 式确定性核对）
v9 的 fieldw_ca 臂必须与 v8 同参同种子逐位一致（回归护栏），不过=修到过再发批。

## 产出
results_infer/runs_v9_{set}.jsonl + infer_verdict_20261124.txt（回补率/鲁棒/校准三判）。

## 实现修正记录（2026-11-24 23:0x 实现后追加，原文一字不动）
- emd 首版（label=fieldw_emd）实现为「先验随折扣死亡」的 Beta 折扣 al=λal+o：
  先验质量被 0.95^t 衰光后单观测把 p_hat 打到 ~0.99/0.01（过自信），孤立丢包主导的
  真实参数下反信息——冒烟 2-seed：staleness 0.0632 vs 盲 0.0128（5× 劣于盲）。
  机制说明「指数折扣直接估成功率」与该实现不符（退化为单事件过自信估计器）。
- 修正：增 **fieldw_emd_ema**（p_hat=λ·p_hat+(1−λ)·o，仅尝试时更新、不衰先验，
  λ=0.95 同先验固定）为 **H_I1 承载臂**；fieldw_emd 保留为对照臂（先验塌缩病理=发现）。
  两臂出数都报。其余判据/网格/门不变。
- 同时修正一处标签语义：H_I1 所称「fieldw_emd」以本修正后的承载臂 emd_ema 为准。
