# Low-voltage Ag₂S link learning — results (2026-11-21)

**Pre-registered verdict: passes, narrowly. Ag₂S learned from reward for the first time, but
nowhere near 70–80%.** Soft link cap, 0.1 V, all gains starting at 4, node perturbation over one
4-hour life.

| Measure (mean of wirings 0–7) | Start | After real reward | After shuffled reward |
|---|---|---|---|
| Cold-start transfer (40 trials) | 0.041 | **0.156** | 0.075 |
| Frozen 1-hour life, meals | 2.9 | **10.7** | 6.0 |
| Wirings ≥ 0.70 transfer | — | 0 / 8 | — |

H1 (after > before): p = 0.039. H2 (real > shuffled improvement): p = 0.047.

## Per wiring (transfer)

| Wiring | Start | Real | Shuffled | Memory index start → learned |
|---|---|---|---|---|
| 0 | 0.00 | 0.12 | 0.03 | 109 → 105 |
| 1 | 0.03 | 0.00 | 0.03 | 11 → 9 |
| 2 | 0.00 | 0.00 | 0.00 | 8.5 → 11 |
| 3 | 0.05 | 0.03 | 0.00 | 4.8 → 4.5 |
| 4 | 0.07 | **0.45** | 0.23 | 108 → 115 |
| 5 | 0.07 | 0.23 | 0.20 | 10.5 → 46 |
| 6 | 0.03 | **0.33** | 0.00 | 21 → 18 |
| 7 | 0.07 | 0.10 | 0.12 | 95 → 4.6 |

- **Storage survives learning** on 7 of 8 wirings (wiring 7 lost it).
- **Warm-state foraging improves more than cold-start:** frozen-life meals rose 2.9 → 10.7 (real)
  vs 6.0 (shuffled). Wirings 1 and 6 reached 34 and 26 meals/hour with frozen learned gains, even
  though wiring 1's cold-start transfer stayed at 0. Learning may partly be teaching the triplet
  to *stay in a good mode once it's in one*, which cold-start trials can't show.
- **These test wirings started much weaker than the map wirings** (mean 0.04 vs 0.38–0.50 on
  201/202 at the same setting), so the ceiling here was set partly by the starting point.
- **No consistent learned gain pattern** (mean per link 3.4–4.7).

## Trajectories (`results/traj_w4.png`, `traj_w6.png`, `traj_w5.png`; three rows each: start, real, shuffled)

Wiring 6: at the start it wanders in large loops. With real reward it makes compact arcs ending in
a slow coiling crawl, and reaches the food in 8 s on one trial. With shuffled reward it barely
moves.

## What this means

- Lowering the voltage made Ag₂S learnable by the same blind, local rule that worked on ESN:
  modestly, but beating its own shuffled control.
- **Blind node perturbation over 4 hours does not reach 70–80% here.** The best single result is
  0.45. The user's next idea, an intelligent curriculum or coach, is the natural lever: start
  from better wirings, keep food close until success is reliable, run longer, and anneal the jitter.
