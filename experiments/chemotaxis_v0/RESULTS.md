# Chemotaxis v0 — results (2026-11-21)

**Pre-registered verdict: both hypotheses fail.** The energy-driven gain walk did not produce
food-seeking. **Exploratory finding: the readout-free triplet *can* do chemotaxis.** Roughly 1–2 in
40 random gain settings follow the gradient reliably; the rule just never finds one.

## Pre-registered results (20 seeds per condition)

| Condition | Meals per life (median) | Transfer success (mean) |
|---|---|---|
| `braitenberg` (positive control) | 42 | 1.00 |
| `triplet_us` (claim under test) | 0 | 0.033 |
| `triplet_us_diff` (exploratory) | 0 | 0.035 |
| `triplet_frozen` | 0 | 0.048 |
| `random_walk` (chance) | 0 | 0.043 |

| Test (one-sided Mann–Whitney U) | p | Verdict |
|---|---|---|
| H1: `triplet_us` meals > `triplet_frozen` | 0.14 | fails |
| H2a: `triplet_us` transfer > `random_walk` | 0.96 | fails |
| H2b: `triplet_us` transfer > `triplet_frozen` | 0.59 | fails |

The controls separate cleanly with default world parameters, so the world works and no
calibration was done. Reproduce with `python experiments/chemotaxis_v0/run.py` (about 2 min).

## Exploratory diagnostics (not pre-registered; run from repo root)

1. **The triplet ignored its sensors** (`diag1.py`). Motors were saturated 78–92% of the time.
   Turning had no correlation with the left–right sensor difference (|r| ≤ 0.09).
2. **Coupling drowned the sensors** (`diag2.py`). With gains drawn from ±1.5, the coupling input
   into A averaged 2.6 against 0.5 from the sensors.
3. **Good gain settings exist** (`diag2.py`, `diag3.py`). Drawing gains from ±0.3 instead, the
   best of 40 random settings per seed, re-tested on 40 fresh trials, reached food 93%, 88% and
   100% of the time (three seeds). Random walk: 5%. Most settings are near chance; roughly
   1–2 in 40 are good.
4. **It is real chemotaxis** (`diag4.py`). Cutting the sensors off those same settings dropped
   success from 82–100% to 0–17%. Median time to food 14–54 s, slower and loopier than
   Braitenberg.

## What this means

- **Expressivity: yes.** Three reservoirs with fixed random wiring, no trained readout, and the
  right six coupling gains turn a chemical gradient into steering.
- **Self-finding: not yet.** The v0 rule fails for two identifiable reasons:
  - It starts in the wrong regime. Gains of ±1.5 put the triplet in self-driven saturation,
    where sensory input barely registers.
  - It has almost no time to search. Gains only move once energy is below 0.5, which leaves
    about 30 s of wandering before death, and death ends the run.

## Candidate v1 (to be pre-registered before running)

- Keep coupling weak enough that sensors matter, for example gains starting within ±0.3.
- Give the search more time than one life: gains persist across deaths (a lineage, closer to
  Ashby's homeostat, which never dies), or a longer energy budget.
- Same controls, same transfer test, plus "dyad vs triplet at equal neuron count."
