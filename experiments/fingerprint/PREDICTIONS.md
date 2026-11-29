# Confirmation on fresh wirings 16–31 (written 2026-11-22, before running)

Exploration on wirings 0–15 tested 21 open-loop features against closed-loop drift efficiency
(the dyno) and against food-finding success. Two substrate features stood out, among ~42 tests:

- `warm_full`: fraction of bridges at full length after 20 s of the shared warm baseline
  (mean over 8 baselines). rho = +0.59 with drift efficiency.
- `left_vs_right_end`: output separation (log10, readout-noise units, 1-s mean) at the end of a 2 s
  left-only vs right-only kick from the warm state (mean over 4 branch times x 8 baselines).
  rho = +0.65 with drift efficiency.

The dyno itself predicted success: drift efficiency rho = +0.73 with untrained warm success.

**Predictions for wirings 16–31 (untrained gains 4, same settings, nothing re-tuned):**

1. P1: dyno drift efficiency correlates positively with untrained warm success (40 trials).
2. P2: `warm_full` correlates positively with drift efficiency.
3. P3: `left_vs_right_end` correlates positively with drift efficiency.
4. P4 (secondary): both features correlate positively with success.

Test: one-sided Spearman, alpha 0.05 each. P2 and P3 are the substrate claims; if both fail,
the exploratory hits were most likely chance.
