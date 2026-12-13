# run1 (no PPO stabilizers) -- NaN divergence record

Protocol identical to run 2 (20000x500=1e7 steps, seeds 877/878, same
checkpoints/val protocol). Both arms diverged to ALL-NaN parameters:
- ppo64_lr1e3: healthy at 2e5 (val 0.977377), NaN by 1e6
- ppo64_lr3e4: healthy at 2e5 (0.855173) and 1e6 (0.987635), NaN by 5e6

The repeated identical val 0.270126 at later checkpoints is NOT a learned
result: all-NaN scores make np.argsort(stable) return fixed first-k indices,
i.e. a degenerate index-based policy. Verified: net parameters contain NaN
(torch.isnan on all params = True) for both archived nets.

Cause class: PPO ratio exp(lp_new - lp_old) overflow / unbounded score logits
(no entropy or logit regularization). Run 2 adds ratio clamp, logit L2,
fail-visible non-finite guards (see scheduler_c2b_ppo.py docstring).
