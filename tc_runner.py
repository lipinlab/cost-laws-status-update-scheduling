#!/usr/bin/env python3
"""H5-tc triple-cell arm (PREREG_20261125 tc): fully-blind deployment =
blind-fitted severity + fitted transitions + belief visibility on the fitted
structure. Patch TIERS to a single t_real layer, then run the v9 infer grid."""
import sys

import scheduler_v3 as s3
import scheduler_v9_infer as v9

s3.TIERS = {"t_real": (0.98579, 0.42690)}
sys.argv = ["v9", "--mode", "fitge", "--tag", "tc_blind", "--p_gb", "0.04545",
            "--p_bg", "0.71930"]
v9.main()
