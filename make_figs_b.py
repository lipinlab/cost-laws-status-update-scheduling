#!/usr/bin/env python3
"""Figures for paper B from the account data (the numbers cited in text)."""
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = '.'

def cell_by_sigma(path, pol_a='aoi_blind', pol_b='fieldw_ca'):
    cell = defaultdict(dict)
    for l in open(path):
        r = json.loads(l)
        cell[(r['seed'], r['N'], r['sigma'], r['beta'], r.get('tier', ''))][r['policy']] = r
    bys = defaultdict(list)
    for k, v in cell.items():
        if pol_a in v and pol_b in v:
            b = v[pol_a]['staleness_mean']
            bys[k[2]].append(1.0 - v[pol_b]['staleness_mean'] / b)
    out = {}
    for s, v in sorted(bys.items()):
        n = len(v)
        m = sum(v) / n
        sd = (sum((x - m) ** 2 for x in v) / (n - 1)) ** 0.5
        h = 1.96 * sd / (n ** 0.5)
        out[s] = (100 * m, 100 * (m - h), 100 * (m + h))
    return out

def marginal_by_sigma(path):
    cell = defaultdict(dict)
    for l in open(path):
        r = json.loads(l)
        cell[(r['seed'], r['N'], r['sigma'], r['beta'], r.get('tier', ''))][r['policy']] = r
    bys = defaultdict(list)
    for k, v in cell.items():
        us = [abs(x['util_mean']) for x in v.values()]
        m = max(us) or 1.0
        bys[k[2]].append((v['fieldw_ca']['util_mean'] - v['waoi_ca']['util_mean']) / m)
    out = {}
    for s, v in sorted(bys.items()):
        n = len(v)
        m = sum(v) / n
        sd = (sum((x - m) ** 2 for x in v) / (n - 1)) ** 0.5
        h = 1.96 * sd / (n ** 0.5)
        out[s] = (m, m - h, m + h)
    return out

# Fig 1: gainscan (composed cut by sigma) -- synthetic reference + real arms
fig, ax = plt.subplots(figsize=(4.6, 3.2))
series = {}
p = 'results_v3/scheduler_v3.jsonl'
if os.path.exists(p):
    series['synthetic'] = cell_by_sigma(p)
for name, p in [('fitted', 'results_real/runs_r3_arm1.jsonl'),
                ('per-source fitted', 'results_real/runs_r3_arm2.jsonl')]:
    if os.path.exists(p):
        series[name] = cell_by_sigma(p)
for name, d in series.items():
    xs = sorted(d)
    ax.plot(xs, [d[x][0] for x in xs], 'o-', label=name)
    ax.fill_between(xs, [d[x][1] for x in xs], [d[x][2] for x in xs], alpha=0.15)
ax.set_xlabel(r'decay heterogeneity $\sigma$')
ax.set_ylabel('composed cut vs age-blind (%)')
ax.set_title('Law 1: the saving grows with heterogeneity')
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'fig_gainscan.pdf'))

# Fig 3: boundary (transform marginal by sigma)
fig, ax = plt.subplots(figsize=(4.6, 3.2))
mseries = {}
for name, p in [('fitted', 'results_real/runs_r3_arm1.jsonl'),
                ('per-source fitted', 'results_real/runs_r3_arm2.jsonl')]:
    if os.path.exists(p):
        mseries[name] = marginal_by_sigma(p)
if os.path.exists('results_v3/scheduler_v3.jsonl'):
    mseries['synthetic'] = marginal_by_sigma('results_v3/scheduler_v3.jsonl')
for name, d in mseries.items():
    xs = sorted(d)
    ax.plot(xs, [d[x][0] for x in xs], 'o-', label=name)
    ax.fill_between(xs, [d[x][1] for x in xs], [d[x][2] for x in xs], alpha=0.15)
ax.axhline(0, color='k', lw=0.8)
ax.axvspan(-0.05, 0.15, color='grey', alpha=0.12)
ax.axvspan(0.15, 0.45, color='grey', alpha=0.07)
ax.set_xlabel(r'decay heterogeneity $\sigma$')
ax.set_ylabel('transform marginal (util units)')
ax.set_title('Law 4: marginal by decay heterogeneity')
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'fig_boundary.pdf'))
print('FIGS WRITTEN', list(series), list(mseries))
