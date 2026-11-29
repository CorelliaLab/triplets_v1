# Chemotaxis v0 — pre-registration

Written 2026-11-21, **before any triplet run**. If anything below changes after results
are seen, the change is logged at the bottom with the reason. Nothing is deleted.

## Question

Can three coupled reservoirs with **no trained readout** — A (sensory), B (left motor),
C (right motor) — plus an energy-driven "wander when hungry, settle when fed" rule on the
coupling gains, produce food-seeking (chemotaxis) in a simple 2D world?

## Setup (fixed before running)

- **World:** 10 × 10 box, walls clamp position. One food source; concentration
  `c = exp(-d / λ)`. Eating radius 0.3. After a meal the food respawns at distance `d_ep`
  from the agent; `d_ep` starts at 1.5 and grows 0.25 per meal up to 4.0 (curriculum).
- **Body:** differential drive, two chemical sensors at ±0.5 rad on the front, wheels with
  first-order inertia, small constant forward drive.
- **Sensor transduction (adaptation):** each sensor reports `log c` minus a slow (2 s) running
  average of the mean of both sensors' `log c`. This removes the shared background level but
  keeps the left–right difference and changes over time (approaching vs. receding). Every
  controller, Braitenberg included, gets these same two signals.
- **Energy:** starts at 1, drains to 0 in ~60 s, resets to 1 on a meal. 0 = death, run ends.
  Lifetime cap 600 s.
- **Controller (triplet):** three ESNs from `rc_lab.models.ESN` (100 units, 8 electrodes each,
  different leak rates). A gets both sensors + both wheel speeds. B and C each get their own
  wheel's error (command − actual speed). Every ordered pair is coupled through electrode
  signals with a signed gain `g` (6 gains). Left wheel command = `tanh` of a fixed random
  projection of B's electrodes; right = same for C. Nothing is trained.
- **Plasticity rule (ultrastability):** when energy < 0.5, every gain takes a random-walk step
  whose size grows as energy falls; when energy ≥ 0.5 gains do not move. Gains clipped to ±1.5.
- **Seeds:** 20 per condition. Same seeds across conditions.

## Conditions

1. `triplet_us` — triplet, directed coupling, ultrastable gains (the claim under test)
2. `triplet_us_diff` — same, diffusive coupling `g·(h_j − h_i)` (exploratory)
3. `triplet_frozen` — triplet, gains fixed at their random initial values
4. `random_walk` — no reservoirs; wheel commands are smoothed noise
5. `braitenberg` — hand-wired crossed sensor→motor wiring (positive control: proves the world
   is solvable)

## Two phases

- **Lifetime phase:** run each condition for one lifetime per seed. Metric: meals eaten.
- **Transfer phase:** freeze the gains each `triplet_us` seed had **at its last meal** (the
  configuration that last worked). Run 20 fresh trials per seed: food at distance 3, random
  heading, 60 s limit, energy rule off. Metric: fraction of trials that reach food. Same test
  for `triplet_frozen` (its fixed gains), `random_walk`, `braitenberg`.

## Hypotheses and decision rules

- **H1 (the rule helps survival):** `triplet_us` meals > `triplet_frozen` meals.
  One-sided Mann–Whitney U across seeds, p < 0.05.
- **H2 (it learned chemotaxis, not just luck):** transfer success of `triplet_us`
  last-meal gains > `random_walk` **and** > `triplet_frozen`. One-sided Mann–Whitney U,
  p < 0.05 for both.
- **Not a test:** "gains change less after a meal". The rule guarantees it.

## What each outcome means

- **Braitenberg fails:** the world is broken. Fix the world; draw no conclusions.
- **H1 holds, H2 fails:** the gain walk is a random search that keeps the agent alive by
  stumbling on food. No sensorimotor coupling was learned. The plasticity rule alone is not
  enough; next would be testing whether the workspace itself holds memory.
- **H1 and H2 hold:** the core claim survives its first test. Next: dyad vs triplet at
  equal neuron count ("why three"), then obstacles.
- **H2 holds without H1:** interesting but odd. Look at it before believing it.

## Calibration rule

World and body parameters (λ, speeds, energy drain) may be tuned **only** using the
`random_walk` and `braitenberg` controls, so that Braitenberg clearly succeeds and random walk
clearly does not. Triplet parameters are fixed as listed and are not tuned on triplet results
in v0.

## Change log

(none yet)
