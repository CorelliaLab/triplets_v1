# Confirmatory run — results (2026-11-22)

Fresh wirings 8–15, low-voltage Ag₂S (soft cap 0.1 V), sensor gain 6, wheel speed ×2, node
perturbation for one 4-hour life. 40 test trials per arm.

**Pre-registered verdict: the learning claim does not pass.** Warm transfer after real-reward
learning beat untrained (H1 p = 0.027) but not shuffled reward (H2 p = 0.13). The coin-flip bar
was missed by a hair: mean warm transfer 0.494 vs the 0.5 bar.

| Warm transfer | Mean of 8 | ≥ 0.70 |
|---|---|---|
| Untrained (gains 4) | 0.31 | 1 |
| Real reward | **0.49** | 3 |
| Shuffled reward | 0.33 | 0 |

| Wiring | Untrained | Real | Shuffled |
|---|---|---|---|
| 8 | 0.30 | 0.45 | 0.68 |
| 9 | 0.35 | **0.85** | 0.38 |
| 10 | 0.00 | 0.10 | 0.03 |
| 11 | 0.20 | 0.15 | 0.23 |
| 12 | 0.12 | 0.17 | 0.35 |
| 13 | 0.70 | 0.65 | 0.33 |
| 14 | 0.68 | 0.75 | 0.57 |
| 15 | 0.10 | **0.82** | 0.10 |

Cold transfer (secondary): untrained 0.24, real 0.34, shuffled 0.37 (no difference; p = 0.31 and
0.70).

## Reading

- **The new settings did most of the lifting.** Untrained gains at sensor gain 6 and speed ×2
  already average 0.31 warm on fresh wirings, vs 0.04 at the old settings (on wirings 0–7).
- **Learning is real on some wirings and noise on others.** Wirings 9 and 15 improved a lot with
  real reward and not with shuffled (0.35 → 0.85 vs 0.38; 0.10 → 0.82 vs 0.10). On wiring 8 and
  12, shuffled did better than real. With 8 wirings, that spread is too wide for the test to pass.
- **Storage survives** (memory index stays > 4 on all 8).
- In-life meal counts again mislead: several runs ate ~0 meals after hour 1 yet transferred well,
  and the reverse.

## Trajectories (`results/traj_w9.png`, `traj_w15.png`, `traj_w10.png`; rows: untrained, real, shuffled)

Untrained and shuffled agents mostly orbit the food in wide circles or sweep past it. Real-reward
agents on wirings 9 and 15 head toward it and close in with small loops (wiring 15: 22 s, 40 s,
12 s; one miss ends right at the food).

## Protocol notes

Settings were chosen on wirings 0–7, so this run used fresh wirings. Learning settings came from
the earlier low-voltage pilots. Nothing was tuned on wirings 8–15.

## Exploratory, after the fact: time to food (`times.py`, `times_summary.py`)

Replays the exact 40 warm trials per wiring (success rates reproduce exactly).

| Wiring | Untrained | Real | Shuffled |
|---|---|---|---|
| 8 | 22.9 s (12) | 19.9 s (18) | 24.6 s (27) |
| 9 | 33.7 s (14) | 28.1 s (34) | 27.8 s (15) |
| 10 | — (0) | 40.3 s (4) | 48.3 s (1) |
| 11 | 49.4 s (8) | 39.4 s (6) | 49.2 s (9) |
| 12 | 40.7 s (5) | 17.0 s (7) | 39.3 s (14) |
| 13 | 40.6 s (28) | 39.9 s (26) | 51.3 s (13) |
| 14 | 33.7 s (27) | 39.8 s (30) | 33.3 s (23) |
| 15 | 33.7 s (4) | 32.0 s (33) | 34.2 s (4) |

Mean time on successful trials (number of successes of 40 in brackets).

- Real reward was faster than shuffled on 6 of 8 wirings (paired Wilcoxon p = 0.039, one-sided).
- Pooled over all successes: real 32.4 s (median 33.3), shuffled 34.8 s, untrained 36.0 s
  (real < shuffled, Mann–Whitney p = 0.10).
- Counting a miss as 60 s: real 46.4 s, shuffled 51.7 s, untrained 52.6 s.
- Caveats: chosen after seeing results; times only exist for successful trials, so arms with
  more successes include harder trials; the warm-up leaves each agent in a different spot, so
  trials aren't identical across arms.

## Exploratory, after the fact: how close agents got (`distance_summary.py` → `results/closest_progress.png`)

Same 320 warm trials per arm. Closest progress = (start − closest) / (start − 0.3); end progress
= (start − end) / start.

| Arm | Closest progress | End progress | Failures: closest / end | Came within 1.0 | Captured, of those |
|---|---|---|---|---|---|
| Untrained | 0.74 | 0.34 | 0.62 / 0.10 | 58% | 53% |
| Real | 0.80 | 0.44 | 0.60 / −0.01 | 69% | **72%** |
| Shuffled | 0.74 | 0.45 | 0.62 / 0.22 | 60% | 55% |

- Getting near is not the hard part: every arm gets about three-quarters of the way. Closest
  progress barely separates the arms (real > shuffled on 5/8 wirings, p = 0.19).
- **Closing in is where learning shows:** capture rate 72% (real) vs 55% (shuffled) and 53%
  (untrained) pooled; per wiring 5/8 (p = 0.098). Wirings 9, 10 and 15 show large capture gains.
- Failed real-reward trials end *farther* from the food than failed shuffled ones (end progress
  −0.01 vs 0.22): when a learned agent misses, it tends to sweep past rather than hover.
- **Recommended measures going forward:** success rate, plus approach rate (came within 1.0)
  and capture rate (reached, given approach), plus time to food on successes. Closest progress
  alone is too close to ceiling to separate arms.
