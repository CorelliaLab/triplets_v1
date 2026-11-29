# v2 re-run of the test bench (written 2026-11-22, before running)

The v1 results (RESULTS.md) were measured on the v1 Ag2S model, whose bridges grow only on
rising voltage. This re-runs the same protocol on Ag2SNWNv2.

**v2 settings**, chosen *without* looking at food success, by matching v1's closed-loop operating
point (junctions ON after 20 s / 120 s of foraging, untrained, wirings 1, 4, 7, 10, 14: v1 3% /
24%, chosen v2 2.4% / 21%): v_set = 50 mV, growth_rate = 1e-11, t_dissolve = 120 s,
on_hold = 0.5. All agent settings unchanged (soft cap 0.1 V, sensor gain 6, wheel speed x2,
untrained link gains 4).

**Measured on wirings 0-31, untrained:** warm food success (40 trials, same trial seeds as
before), test-bench drift efficiency and heading (same protocol and seeds), and the two
substrate features (warm_full, left_vs_right_end; 8 baselines, open loop).

**Predictions** (one-sided Spearman, alpha 0.05, n = 32):
- Q1: bench drift efficiency correlates positively with food success (did so under v1 at ρ ≈ 0.7).
- Q2: |heading angle| correlates negatively with food success.
- Q3: warm_full correlates positively with bench drift efficiency.
- Q4: left_vs_right_end correlates positively with bench drift efficiency.

Descriptive, no prediction: whether wirings rank similarly under v1 and v2 (food success ρ).
