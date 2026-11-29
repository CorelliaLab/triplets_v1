# Ag₂S agent — results (2026-11-21)

**Pre-registered outcome: no foragers, so Step 2 (keep vs wipe) did not run.** The best of 40
random Ag₂S triplet agents reached food 23% of the time on 40 fresh trials (random walk: ~5%);
the bar was 50%.

## Step 1: capacity search (`search.py`)

| Config (wiring, loop gain, sensor gain) | 8-trial selection score | 40 fresh trials |
|---|---|---|
| 11, 4, 3 | 0.25 | 0.23 |
| 14, 1, 3 | 0.25 | 0.10 |
| 10, 1, 3 | 0.25 | 0.03 |

Most of the 40 configurations scored 0.

## Why (exploratory, `diagnose.py`, 8 wirings per gain, sensor gain 3)

| Loop gain | Links pinned at 1 V | |corr(sensor difference, turn)| |
|---|---|---|
| 1 | 0% | 0.16 |
| 2 | 45% | 0.03 |
| 4 | 71% | 0.01 |
| 6 | 76% | 0.04 |

The loop gain that lets the triplet hold a lasting state (≥ 3, kick test) pins the links at
their 1 V rail most of the time, and steering stops depending on the sensors. At gain 1 the
sensors matter a little more, but nothing is stored. **Holding a state and listening to the
world pull against each other in this design.** It is the same tension as the untuned ESN in
v0, now in a substrate that can store.

## What this suggests (not tested)

The storage and the sensory path need different operating points in the same system: some
junctions or links held by circulating activity, others kept unsaturated so input still gets
through. Possible ways in:

- different loop gains per link, e.g. a strong B↔C loop with weaker links into and out of A;
- a softer saturation than a hard clip;
- a larger sensory voltage swing relative to the loop.

## Exploratory follow-up (not pre-registered): does the held state help the next search?

Best agent (wiring 11, loop gain 4, sensor gain 3), 30 five-food layouts.
`keep_wipe_warm.py`, `postmeal_control.py`, `trajectories.py`.

| Arm | What happens after each meal | Foods eaten (mean) | Runs with ≥ 2 foods |
|---|---|---|---|
| keep | state kept | 0.87 | 8 / 30 |
| wipe | reset to cold rest | 0.43 | 1 / 30 |
| warm swap | active state from a random moment of another run | 0.57 | 5 / 30 |
| post-meal swap | state from right after a meal in another run | 0.83 | 10 / 30 |

Paired Wilcoxon, one-sided: keep > wipe p = 0.009; keep > warm swap p = 0.024; keep > post-meal
swap p = 0.50.

**Reading:** the benefit is not specific to the run's own history. **Eating puts the triplet
into a lasting post-meal mode that forages better than its cold or randomly active states.**
That is a useful trace of a positive event held in the dynamics, but not progressive learning,
and it comes from one agent configuration, exploratory. It needs a pre-registered replication
on more configurations before it counts.

Figures `results/ag2s_traj_keep.png` / `ag2s_traj_wipe.png`: path, every bridge over time, and
flickering-junction count. Meals visibly switch the flicker regime and the movement style. In
one run, the agent locks into a steady circular orbit around the last food without reaching it.
