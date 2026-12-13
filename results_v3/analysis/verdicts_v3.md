# scheduler_v3 verdicts (PREREG_20261007)

## V-H1 gain(sigma): FieldW-CA − wAoI-CA (paired, pooled)
| sigma | dUtil | 95% CI | wins |
|---|---|---|---|
| 0.0 | -0.000028 | [-0.000031,-0.000024] | 13/240 |
| 0.3 | +0.000033 | [+0.000012,+0.000056] | 162/240 |
| 0.6 | +0.000266 | [+0.000222,+0.000320] | 210/240 |
| 0.9 | +0.000721 | [+0.000637,+0.000818] | 227/240 |

## V-H2 CSI value: FieldW-CA − FieldW-blind (paired)
| tier | sigma | dUtil | 95% CI | wins |
|---|---|---|---|---|
| t1 | 0.3 | +0.001907 | [+0.001710,+0.002104] | 120/120 |
| t1 | 0.6 | +0.002293 | [+0.002063,+0.002534] | 120/120 |
| t1 | 0.9 | +0.003122 | [+0.002791,+0.003435] | 120/120 |
| t2 | 0.3 | +0.002895 | [+0.002614,+0.003170] | 120/120 |
| t2 | 0.6 | +0.003556 | [+0.003203,+0.003892] | 120/120 |
| t2 | 0.9 | +0.004873 | [+0.004369,+0.005352] | 120/120 |

## Decomposition ladder (sigma=0.9, N=50, beta=0.1, t1):
staleness 1-U per policy, 30-seed means

* aoi_blind: staleness = 0.03014
* aoi_ca: staleness = 0.02148
* waoi_ca: staleness = 0.01664
* fieldw_ca: staleness = 0.01577
* fieldw_blind: staleness = 0.02128
* random: staleness = 0.04556

## Sanity (sigma=0 blind arms, w uniform tier):
* aoi_blind util=0.98678005  fieldw_blind util=0.99087097
* bitwise equality asserted in runner (fail-fast) over 30 seeds

## Starvation floor:
* max starve_events over all 5760 runs = 0 (k>=1 floor; claim withdrawn, same as 20261006)
