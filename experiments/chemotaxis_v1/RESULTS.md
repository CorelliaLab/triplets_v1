# Chemotaxis v1 — results (2026-11-21)

**Pre-registered verdict: the test mostly could not run, and where it could, it failed.** With
gains scaled to a target joint spectral radius, too few seeds found ≥ 3 foods. **Fallback
(descriptive): the v0 search-picked triplets forage well, but they show no sign of
experience carrying over.** Searches do not become more direct, and wiping the state after
every meal changes nothing.

## Pre-registered sweep (20 seeds per arm, 5 foods, 300 s)

| Joint radius ρ_J | Foods eaten, median (max) keep / wipe | Runs with ≥ 3 foods keep / wipe | Median directness slope keep / wipe | p (keep > wipe) |
|---|---|---|---|---|
| 1.0 | 0 (5) / 0 (5) | 4 / 5 | −0.002 / +0.002 | not tested (< 5) |
| 1.2 | 0 (5) / 0 (5) | 3 / 3 | +0.006 / +0.006 | not tested |
| 1.4 | 0 (5) / 0 (5) | 5 / 3 | +0.032 / +0.017 | not tested |
| 1.7 | 1 (5) / 1 (5) | 6 / 5 | −0.011 / −0.017 | 0.40 (fails) |
| 2.0 | 0 (4) / 0 (3) | 2 / 3 | −0.020 / +0.004 | not tested |

Braitenberg ate 5/5 on every layout; its directness slope is −0.002 (flat). Reproduce with
`python experiments/chemotaxis_v1/run.py` (about 3 min).

## Fallback, as pre-registered (descriptive, not a test)

The three v0 search-picked triplets, on 30 five-food layouts each.
`python experiments/chemotaxis_v1/fallback.py`.

| Config | Joint radius | Arm | All 5 eaten | Mean directness, search 1 → 5 |
|---|---|---|---|---|
| seed 0, draw 38 | 1.33 | keep | 23/30 | 0.44, 0.39, 0.32, 0.30, 0.33 |
| | | wipe | 22/30 | 0.44, 0.38, 0.40, 0.31, 0.28 |
| seed 1, draw 39 | 1.51 | keep | 21/30 | 0.37, 0.35, 0.33, 0.27, 0.27 |
| | | wipe | 20/30 | 0.37, 0.34, 0.30, 0.31, 0.32 |
| seed 2, draw 19 | 1.37 | keep | 30/30 | 0.31, 0.21, 0.28, 0.23, 0.24 |
| | | wipe | 30/30 | 0.31, 0.22, 0.23, 0.26, 0.18 |
| Braitenberg | — | — | 30/30 | 1.05, 1.12, 1.07, 1.08, 1.08 |

- Directness drifts *down* across searches in both arms by similar amounts. That is the
  geometry confound the wipe control exists for: the foods left over later tend to be farther away.
- Keep and wipe are indistinguishable. Whatever the triplet carries from one search to the
  next, it isn't making the next search more direct.
- Braitenberg goes slightly above 1 because the metric measures to the food's centre, while
  eating happens at the edge of the 0.3 radius. This is a minor metric quirk; it doesn't affect
  the keep/wipe comparison.

## Exploratory observation

Every triplet that found food in v0 has a joint spectral radius between 1.33 and 1.51: each
cortex is in the echo-state regime on its own (0.96 uncoupled), and the coupled whole sits
just past 1. The untuned v0 triplet sat at 4.7, in self-driven chaos. This is a linearisation
around rest, so the exact numbers are approximate.

## What this means

The fixed-substrate triplet is a competent forager *when the gains are right*, and foraging
lives just above joint radius 1. But in these reservoirs, nothing about a successful search
persists in the dynamics strongly enough to shape the next one. With cortices individually
in the echo-state regime, the workspace still behaves as a fading-memory system on the
timescale of a search (tens of seconds).
