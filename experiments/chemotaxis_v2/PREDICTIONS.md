# Chemotaxis v2 — memory curves paired with behaviour (descriptive)

Written 2026-11-21, before running. This round **measures**; it has no pass/fail tests.
These are my predictions, written down so that surprises are visible as surprises.

## A. Memory curves of the coupled triplet

Method: the linear MC procedure from the user's toolkit paper (Simmons 2026, §3.4). i.i.d.
uniform input enters A as a left–right sensor difference (±0.15 per sensor, same scale as
real sensor signals). A ridge probe reads all 300 internal states and reconstructs u(t − k)
for k = 1 … 600 steps (0.05–30 s). MC_k = test-set R². The probe is a measuring instrument
only; it is never part of the agent. Horizon = first k where MC_k < 0.1.

Sweep: leak-rate multiplier {1, 0.3, 0.1} × joint radius {uncoupled, 1.2, 1.4, 2.0}, seed 2.
Plus the v0 search-picked config (seed 2, draw 19).

Predictions:
- Default leaks: horizon under 100 steps (5 s) at every radius. A search needs 400–1200.
- Leak × 0.1: horizon grows several-fold but stays under 400 steps.
- Radius 2.0: memory shorter than 1.4 (chaos scrambles the past).

## B. Five-food runs, memory and coupling tracked over time

Config: seed 2, draw 19 (the forager). 30 layouts; the probe is fitted on layouts 100–119 and
evaluated on 120–129, so it never scores the run it was fitted on.
Arms: sensing {log (as before), raw concentration} × {keep, wipe}.
Tracked over each run (5 s rolling windows, meal times marked):
- **coupling:** correlation between sensor difference (L − R) and turning (right − left wheel)
- **memory:** probe R² for the sensor difference 5 s ago, minus what the current sensors alone
  predict (sensor signals are smooth, so part of the "past" is visible in the present)

Predictions:
- Log sensing: coupling and memory look the same in keep and wipe; neither builds over meals.
- Raw sensing: coupling spikes near food (the signal is loud there). Foraging may get worse,
  because the gains were picked under log sensing.
