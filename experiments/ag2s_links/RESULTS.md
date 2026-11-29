# Ag₂S link learning — results (2026-11-21)

**Pre-registered verdict: node perturbation on the Ag₂S triplet's links does not learn.** Cold-start
transfer 0.125 → 0.131 with real reward vs 0.109 with shuffled reward (H1 p = 0.58, H2 p = 0.14).
The same rule worked on the ESN triplet (0.23 → 0.70).

| Measure (mean of 8 wirings) | Start (all gains 4) | After real reward | After shuffled reward |
|---|---|---|---|
| Cold-start transfer (40 trials) | 0.125 | 0.131 | 0.109 |
| Frozen 1-hour life, meals | 4.0 | 4.2 | 1.3 |
| Meals/h during life, median by hour | — | 5.5, 2.5, 0, 0.5 | 2.5, 0, 0.5, 0 |

- **Gains barely moved:** the mean learned gain per link stayed at 2.9–4.1 (start 4). The links
  into A drifted down slightly (A←C 2.86, A←B 3.40), the direction we hypothesised, but too
  little to matter.
- **In-life meal counts mislead here:** with *shuffled* reward, wiring 0 rose to 42 meals/h. Gains
  drifting by chance into a good region look like learning during the life, which is why the
  shuffled control is needed.
- **Storage after learning (kick-test memory index, start → learned):** 2.1→2.1, 1.1→1.3,
  4.1→2.6, 8.9→2.7, 2.5→3.5, 3.5→3.5, 2.0→3.6, 1.8→1.3. Storage mostly survives. The one strong
  storer (wiring 3) lost most of its index and did not gain foraging.
- **Best individual case:** wiring 4, transfer 0.03 → 0.17; tight loops became sweeping arcs
  (`results/traj_w4.png`). Also `traj_w1.png`, `traj_w7.png`.

## Exploratory arms

- **Input noise (no learning, gains 4):** transfer 0.125 (none), 0.122 (0.02 V), 0.097 (0.1 V).
  Noise on the inputs did not help.
- **Gain jitter during transfer (pilot):** no help either (0.12 with jitter vs 0.20 without). The
  noise in node perturbation is exploration for learning, not a foraging aid.
- **Desynchronisation reward (ESN, synchrony rule with the sign flipped, pilot seeds 100–103):**
  0.05→0.00, 0.00→0.00, 0.80→0.90, 0.60→0.00. It doesn't learn either; flipping the sign doesn't
  fix the synchrony rule.

## Likely reasons (interpretation)

- At gains ~4 the links sit at the 1 V rail most of the time, so small gain changes barely
  change the link voltage. The reward has almost no gradient to follow; node perturbation can
  only climb a slope it can feel.
- The starting agents almost never ate (median ~0–5 meals/h), so the learning signal was sparse.
- On ESN, by contrast, the gains act linearly on the signals and the same jitter changes
  behaviour.
