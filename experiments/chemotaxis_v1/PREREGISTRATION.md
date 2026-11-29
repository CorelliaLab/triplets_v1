# Chemotaxis v1 — five foods, learning held in dynamics only

Written 2026-11-21, **before any v1 run**. Changes after results are logged at the bottom.

## Question

With a fixed substrate (no weight, gain or parameter changes of any kind, no reward or taste
channel), does the triplet's search become **more direct** with each food it finds? The only
way experience can be kept is in the state of the coupled dynamics.

## Setup

- **World:** 10 × 10 box, 5 food items placed at once (≥ 1.5 from the start, ≥ 1.0 apart,
  ≥ 1.0 from the walls). The sensed field is `log Σ exp(-d_i / λ)` over the remaining food,
  with λ = 1. Eaten food disappears. Run ends after all 5 are eaten or 300 s.
- **Body and sensors:** unchanged from v0 (adapting sensors, wheel inertia, forward drive).
- **Triplet:** unchanged from v0 (A sensory, B left motor, C right motor, 100 units, 8
  electrodes, cortex spectral radius 0.95, leaks 0.5 / 0.3 / 0.3, directed coupling).
  **No plasticity, no energy.**
- **Dial: joint spectral radius ρ_J.** This is the largest eigenvalue magnitude of the whole
  triplet linearised at rest (cortices + links). For each seed, the six gains keep the
  direction of their random initial draw and are scaled so that ρ_J hits the target.
  Targets: 1.0, 1.2, 1.4, 1.7, 2.0. Uncoupled ρ_J ≈ 0.96.
- **Seeds:** 20 per target.

## Conditions

- `keep`: state carries over after each meal (memory allowed).
- `wipe`: all reservoir states reset to zero right after each meal (memory destroyed). Same
  seed, so the same foods and the same start.
- `braitenberg`: reference for how direct a gradient follower is on these layouts.

## Metric

**Directness** of the search for the k-th food = straight-line distance from where that
search began to the food that was eaten ÷ path length actually travelled (1 = straight line).

## Hypothesis and decision rule

- **H (learning in dynamics):** in `keep`, directness rises with find index, and rises more
  than in `wipe`.
- **Test:** among runs that ate ≥ 3 foods, take each run's directness slope (least squares,
  directness vs find index). One-sided Mann–Whitney U, `keep` slopes > `wipe` slopes, at each
  ρ_J separately; Holm correction across the 5 targets. Report how many runs qualify.
- **Why the wipe control matters:** later searches can look more direct for geometric reasons
  (fewer foods left, simpler field, the agent ends up nearer the others). Those reasons apply
  equally to `wipe`. Only a difference *between* `keep` and `wipe` counts as memory.

## Outcomes

- **No ρ_J has enough qualifying runs (< 5 per arm):** the triplet can't find food at all at
  these settings. Fall back, as the user proposed, to the v0 search-picked configurations
  (seed 0 draw 38, seed 1 draw 39, seed 2 draw 19) and look at them descriptively, with
  `keep` vs `wipe` side by side. Exploratory, not a test.
- **H holds at some ρ_J:** first evidence that experience is held in the dynamics. Look at
  the figures before believing it.
- **H fails everywhere with enough runs:** the substrate as built does not hold the pattern.
  That is a statement about these reservoirs, not about the idea.

## Figures (descriptive)

Paths coloured by find index (light → dark), start and all foods marked, settings printed.
Shown for a few `keep` runs, their `wipe` twins, and Braitenberg on the same layouts.

## Change log

(none yet)
