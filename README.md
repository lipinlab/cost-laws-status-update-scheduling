# Cost Laws of Cognitive Status-Update Scheduling — Reproduction Supplement

A scheduler that buys fewer refreshes at equal staleness with no training and no
new sensors.

This artifact accompanies the manuscript *Cost Laws of Cognitive Status-Update
Scheduling: What the Composition Buys, What Knowledge Costs, and Where the Saving
Stops Paying*. It ships the as-run scripts, pre-registration records, raw outputs,
verdict files, and figures behind every number in the paper. MANIFEST.md is the
entry point: full arguments, registered run totals, and per-result reproduction
rows.

## Repository map

- **scripts** — top-level `*.py`: as-run runners (`scheduler_v3.py`,
  `scheduler_v9_infer.py`, `tc_runner.py`, `r3_arm1_runner.py`, `r3_arm2_runner.py`,
  and the boundary/learning-curve suites), fitting (`fit_ge_blind.py`,
  `analyze_mawi_loss_v3.py`), figure generation (`make_figs_b.py`), and the
  fast checkers (`check_laws.py`, `claim_trace4.py`)
- **data** — `data/` input snapshot manifest (word-vector file hash and QC record);
  `data_mawi/` blind Gilbert-Elliott fit output and packet-level loss statistics (derived from the public MAWI trace; raw dump not shipped, upstream terms apply), and
- **prereg** — `PREREG_*.md` pre-registration records: hypotheses, designs, grids,
  seeds, and frozen criteria, kept as registered before the runs
- **verdicts** — `results_*/` per-suite raw run outputs (`.jsonl`) together with
  their derived analysis and verdict text files
- **figures** — `manuscript/fig_gainscan.pdf`, `manuscript/fig_boundary.pdf`; the
  manuscript tex source and its number registry live in `manuscript/`

## Reproduction quick start

Run from the artifact root with python3. The two fast checks run in seconds:

    python3 check_laws.py
    python3 claim_trace4.py manuscript/numbers_ledger.md manuscript/paper_B_TCCN.tex .

Expected: `CHECK LAWS: PASS` (ladder steps and total within stated tolerances),
and the account check prints a per-row source-trace summary (MISSING/UNREGISTERED
counts). The full grids take hours; their outputs are shipped, so every checkpoint
can be read from the verdict files without a rerun:

    python3 fit_ge_blind.py data_mawi/201001011400.dump.gz 100
    python3 scheduler_v9_infer.py
    python3 r3_arm1_runner.py
    python3 r3_arm2_runner.py
    python3 tc_runner.py

`fit_ge_blind.py` consumes a public MAWI WIDE backbone trace (2010-01-01 14:00
sample) from the MAWI traffic archive; the packet dump is not shipped, while the
fitted output and its checkpoints are. See MANIFEST.md for per-row commands,
arguments, inputs, and checkpoints.

## Citation

If you use this artifact, please cite:

> Cost Laws of Cognitive Status-Update Scheduling: What the Composition Buys,
> What Knowledge Costs, and Where the Saving Stops Paying.
>
> [DOI to be deposited on acceptance]

## License

Code: BSD-3-Clause (SPDX canonical text), Copyright (c) 2026
Dengzhou Lipin Artificial Intelligence Technology Co., Ltd.

Patents: see PATENTS.md. The BSD-3-Clause license conveys copyright only and
grants no patent license. The copyright holder maintains a portfolio of patent
applications covering the mechanisms described in the associated publications;
good-faith non-commercial research use of this software as published is not
asserted against, while any commercial implementation of the covered
mechanisms requires a separate license.
