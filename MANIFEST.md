# Run Manifest — full arguments for the reproduction path

This file is the reproduction map referenced by the manuscript (Table V caption;
Section VIII). It maps every reproduced result to its exact command, argument source,
inputs, outputs, and executable checkpoint. Seeds are fixed at 2026100700–2026100729;
all hypotheses were pre-registered before the runs (see the PREREG files in this
artifact). The per-family run totals cited by the manuscript are inlined below.

## Per-family run totals (source of record)

*inlined from companion draft (not shipped) 2026-12-13*

| Suite | Runs | Role |
|---|---|---|
| scheduler_v3 (main cell) | 5,760 | main evidence |
| scheduler_ab_v2 (iid consistency) | 7,200 | consistency check |
| consolidation v4 (round 1) | 8,640 | attribution: identity + self dynamics |
| assoc v5 (round 2) | 4,320 | attribution: weak manipulation (as measured) |
| inject v6 (round 3) | 5,760 | attribution: activation injection + manipulation check |
| whittle_ext + joint_dp | 960 + oracles | pricing |
| scheduler_v3_drl | 1,920 | learning baseline |
| **Total** | **34,560** | paired runs, fixed seeds (family sum check: 5760+7200+8640+4320+5760+960+1920) |

## Registered totals (as stated in the manuscript, Section VIII)

| Family | Total | Source of record |
|---|---|---|
| The laws (Laws 1–4 runs) | 34,560 paired runs | run manifest (inlined above); family breakdown rows in manuscript/numbers_ledger.md (5760+7200+8640+4320+5760+960+1920) |
| The inference study (Law 5 belief arms) | 17,280 runs | PREREG_20261124_infer (grid section; amendment trail 15,840 to 17,280 recorded in the artifact) |
| The parameter arms | 5,760 runs | r3_arm1_runner.py (2,880 rows) + r3_arm2_runner.py (2,880 rows), results_real/runs_r3_arm{1,2}.jsonl |
| The triple arm (fully blind) | 5,760 runs | tc_runner.py; per-verdict inner count 2,880 rows in results_infer/tc_verdict_20261125.txt |

Counting note: verdict files count grid rows per arm; the manifest totals count paired
runs across arms and structures. Both figures are quoted from their own source of record.

## Per-result reproduction rows (mirrors manuscript Table V)

| Result | Command (run from artifact root) | Full arguments | Inputs | Outputs shipped | Checkpoint |
|---|---|---|---|---|---|
| Laws 1–2 | python3 check_laws.py | none (script reads results_v3/scheduler_v3.jsonl) | shipped | stdout | ladder (28.7, 22.5, 5.2) (the checker prints the last rung as 5.3 from pooled means; the manuscript displays 5.2, the registered decomposition factor at displayed precision; the two estimators agree within +-0.1 and the rung CI) ±0.1, total 47.7 ±0.3; prints CHECK LAWS: PASS |
| Blind GE fit | python3 fit_ge_blind.py data_mawi/201001011400.dump.gz 100 | argv: trace path; min packets per flow (100) | external: MAWI WIDE trace 2010-01-01 14:00 (public archive, not shipped) | data_mawi/ge_fit_blind_20261125.json | flows = 461 |
| Belief arms | python3 scheduler_v9_infer.py | grid in PREREG_20261124_infer grid section: N in {20,50} x sigma in {0,0.3,0.6,0.9} x 30 seeds x beta in {0.1,0.3} x {t1,t2} x 3 channel parameter sets x 5 policies | shipped (regenerates) | results_infer/runs_v9_*.jsonl | recovery = 87.8% (results_infer/infer_verdict_20261125.txt) |
| Parameter arms | python3 r3_arm1_runner.py / python3 r3_arm2_runner.py | grids in source: s3.NS x s3.SIGMAS x s3.SEEDS x beta (0.1,0.2) x 6 policies; fitted tiers printed at run start | shipped (regenerates) | results_real/runs_r3_arm1.jsonl, runs_r3_arm2.jsonl | rows = 2880 each |
| Fully blind triple | python3 tc_runner.py | in source: single t_real tier (0.98579, 0.42690); --mode fitge --p_gb 0.04545 --p_bg 0.71930 (PREREG_20261125_tc excerpt) | shipped (regenerates) | results_infer/runs_v9_tc_blind.jsonl | cut = 27.1% (results_infer/tc_verdict_20261125.txt) |
| Account check | python3 claim_trace4.py manuscript/numbers_ledger.md manuscript/paper_B_TCCN.tex . | argv: registry, manuscript, source root | shipped | stdout | MISSING = 0, UNREGISTERED = 0 |

Fast executable assertions: rows 1 and 6 run in seconds. Rows 2–5 re-run full grids
(hours); their raw outputs and verdict files are shipped, so the checkpoints are
verifiable from the artifact without a rerun.

## C-tier additions (2026-12-12, order-dependence check)
| Item | What | Where |
|---|---|---|
| PREREG_C_20261212.md | preregistration for the order-dependence / learner-curve suite | preregistration record (internal archive, not shipped) |
| results_c3/factorial.jsonl | 8-subset factorial runs (3 new arms W/T/CT, 2880 rows) | this supplement |
| results_c3/shapley_table.md | per-seed Shapley +/- SE, pooled and by cell | this supplement |
| results_c3/six_orders.txt | all six factor orders, rungs +/- SE | this supplement |
| results_c3/verdict_c3.txt | H-C3 verdict + consistency gate vs the registered order | this supplement |
| scheduler_c3_factorial.py | as-run script (G-gate reproduces scheduler_v3 rows bitwise) | this supplement |

## C-tier results (2026-12-12, proof-of-solution envelope)
| Item | What | Where |
|---|---|---|
| results_c1/ | six DQN configs x 1e7 steps learning curves + reference-cell paired | this supplement |
| results_c2/ | imitation warm-start (BC 98.5%) + DQN fine-tune curves | this supplement |
| results_c2b/ | PPO-lite (Gumbel top-k) curves + cell scan (run1 NaN archived) | this supplement |
| results_c4/ | sigma-drift boundary map (L* beyond scan) + identifiability AUC | this supplement |
| results_c4b/ | p-drift boundary map (L*<=100, EMA bandwidth, frozen-rate tax) | this supplement |
| scheduler_c1_curves.py, scheduler_c2_imitation.py, scheduler_c2b_ppo.py, scheduler_c4_boundary.py, scheduler_c4b_pdrift.py | as-run scripts | this supplement |
