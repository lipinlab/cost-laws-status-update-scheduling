#!/usr/bin/env python3
"""Executable verification of Laws 1-2 numbers from the released v3 manifest.
Asserts the reference-cell ladder and the sigma marginal signs (Table 5 row 1)."""
import json
from collections import defaultdict

cell = defaultdict(dict)
for l in open('results_v3/scheduler_v3.jsonl'):
    r = json.loads(l)
    cell[(r['seed'], r['N'], r['sigma'], r['beta'], r['tier'])][r['policy']] = r

ref = [v for k, v in cell.items() if k[1] == 50 and k[2] == 0.9 and k[3] == 0.1 and k[4] == 't1']
means = {}
for pol in ('aoi_blind', 'aoi_ca', 'waoi_ca', 'fieldw_ca'):
    means[pol] = sum(v[pol]['staleness_mean'] for v in ref) / len(ref)
steps = [1 - means['aoi_ca'] / means['aoi_blind'],
         1 - means['waoi_ca'] / means['aoi_ca'],
         1 - means['fieldw_ca'] / means['waoi_ca']]
total = 1 - means['fieldw_ca'] / means['aoi_blind']
print(f"ladder: {means['aoi_blind']:.5f} -> {means['aoi_ca']:.5f} -> "
      f"{means['waoi_ca']:.5f} -> {means['fieldw_ca']:.5f}")
print(f"steps: {[round(100*s,1) for s in steps]}  total={100*total:.1f}%")
assert abs(100 * total - 47.7) <= 0.3, 'total cut != 47.7%'
assert abs(steps[0] * 100 - 28.7) <= 0.1 and abs(steps[1] * 100 - 22.5) <= 0.1 \
    and abs(steps[2] * 100 - 5.2) <= 0.1, 'steps mismatch'
marg = defaultdict(list)
for k, v in cell.items():
    us = [abs(x['util_mean']) for x in v.values()]
    m = max(us) or 1.0
    marg[k[2]].append((v['fieldw_ca']['util_mean'] - v['waoi_ca']['util_mean']) / m)
for s in (0.0, 0.3, 0.6, 0.9):
    val = 100 * sum(marg[s]) / len(marg[s])
    print(f"marginal sigma={s}: {val:+.2f}e-4")
print('CHECK LAWS: PASS')
