# Ag₂S storage–learnability map — results (2026-11-21, descriptive)

**Lowering the voltage scale to near the junctions' own threshold changed everything.** At
0.1 V, Ag₂S triplets with equal, untuned link gains (4) hold far stronger lasting states (median
memory index 16–95, vs 1.9 at 1 V) *and* forage better: wiring 202 (soft cap) 0.50 and wiring 201
(hard cap) 0.38 transfer success on 40 trials, vs 0.15 / 0.03 in the old 1 V regime on the same
wirings. The best Ag₂S agent before this was 0.23 (after a 40-config search).

Figures: `results/map.png` (medians over wirings 200–202), `results/traj_low_voltage_w202.png`,
`traj_low_voltage_w201.png`. Raw: `results/map_w*.json`; checks: `check_points.py`.

## Against the written predictions

- **User (higher cap → more storage and bigger slope):** not supported. At 2 V, storage was no
  higher than at 1 V (median index 1.3–1.8 vs 1.3–2.2), and the slope was mixed (higher on
  wiring 200, lower on 201 and 202).
- **Claude (higher cap → bigger slope, less storage):** storage half-right (slightly lower); slope
  not consistently bigger.
- **Low voltage (no one predicted storage):** storage jumped by one to two orders of magnitude.
  Pinning is high there too (55–98% at gain ≥ 4), so storage still goes with saturation: the
  junction physics near threshold plus a cap that is easy to hit.
- **Slope (learnability):** no setting is consistently steeper than the failed 1 V / gain 4
  setting (median 0.13). At 0.1 V / gain 4: 0.10 (hard), 0.12 (soft). Individual points vary a
  lot by wiring (e.g. hard 0.1 V gain 4: 0.002, 0.151, 0.095).

## Caveat on the slope measure

It compares scores at gains ±10% on the same 8 trials. On a rugged landscape a tiny change can
flip a trial between success and failure, so a large slope may mean *rough* rather than *useful
to climb*. It says whether gain changes matter, not whether they point anywhere.

## Transfer checks (40 trials, equal gains, no learning)

| Wiring | Setting | Transfer | Memory index |
|---|---|---|---|
| 202 | soft cap, 0.1 V, gain 4 | **0.50** | 16 |
| 202 | soft cap, 1 V, gain 6 | 0.40 | 2.1 |
| 201 | hard cap, 0.1 V, gain 4 | **0.38** | 95 |
| 202 | hard cap, 0.1 V, gain 6 | 0.33 | 380 |
| 202 | hard cap, 1 V, gain 4 (old regime) | 0.15 | 3.6 |
| 202 | hard cap, 0.1 V, gain 4 | 0.10 | 41 |
| 200 | hard cap, 0.1 V, gain 2 | 0.05 | 2.4 |
| 200 | hard cap, 1 V, gain 4 (old regime) | 0.03 | 1.9 |

## What it suggests

The Ag₂S triplet was being driven 50–100× above its junction threshold. Near threshold it
becomes a much better substrate: it stores strongly and, on some wirings, forages without any
learning. Node-perturbation learning should be retried in this regime (soft cap, 0.1 V), pre-
registered, starting from equal gains, with the shuffled control and trajectories.
