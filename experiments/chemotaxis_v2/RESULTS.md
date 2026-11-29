# Chemotaxis v2 — results (2026-11-21, descriptive)

**The triplet's workspace remembers about 1 second; a search lasts 20–60 s.** Nothing
measured holds information across a search, so successive foods can't build on each other
here. Slowing the leak stretches memory thin instead of extending it. Coupling past a joint
radius of about 1.2 on top of a slow leak erases memory entirely.

## A. Memory curves (`memory_curves.py`, `plot_memory.py` → `results/memory_curves.png`)

| Setting | Joint radius | Total MC | MC at 1 s | 5 s | 20 s |
|---|---|---|---|---|---|
| forager (seed 2, draw 19) | 1.37 | 8.5 | 0.12 | 0.004 | 0.000 |
| uncoupled, default leak | 0.96 | 8.0 | 0.12 | 0.001 | 0.001 |
| coupled to 1.2 / 1.4, default leak | 1.2 / 1.4 | 10.8 / 10.4 | 0.21 / 0.21 | 0.001 / 0.002 | 0.000 / 0.001 |
| coupled to 2.0, default leak | 2.0 | 0.9 | 0.000 | 0.000 | 0.000 |
| uncoupled, leak × 0.3 | 0.99 | 7.2 | 0.09 | 0.015 | 0.000 |
| uncoupled, leak × 0.1 | 1.00 | 5.8 | 0.06 | 0.019 | 0.003 |
| coupled (any radius ≥ 1.2), leak × 0.1 | ≥ 1.2 | ≤ 0.3 | ~0 | ~0 | ~0 |

Against the written predictions:
- **Horizon under 5 s at every radius:** confirmed.
- **Slow leak extends memory several-fold:** wrong. It smeared memory instead: recovery
  1 step back fell from 0.99 to 0.25, leaving only a faint trace (≤ 0.02) out to about 5 s.
  The instrument was checked: standardising the probe and changing its penalty did not
  change this.
- **Radius 2.0 shorter:** confirmed (almost no memory at all).
- **Coupling to radius 1.2–1.4 (default leak):** total MC rose slightly, 8.0 → 10.8, but only
  at short lags.

## B. Paired runs (`paired_runs.py` → `results/paired_*.png`)

Forager on 30 five-food layouts; per-search averages over the 10 unseen layouts.

| Sensing, state | Foods eaten | Sensor→turn coupling, search 1 → 5 |
|---|---|---|
| log, kept | 5.0 | −0.06, +0.25, +0.27, +0.20, +0.10 |
| log, wiped | 5.0 | −0.06, +0.21, +0.27, +0.29, +0.16 |
| raw, kept | 2.5 | −0.05, −0.08, −0.06 |
| raw, wiped | 2.5 | −0.05, −0.04, −0.08 |

- Coupling rises after the first meal, **identically in kept and wiped**. So the rise is about
  where the agent is (among other foods), not about what it carries over.
- Raw-concentration sensing breaks this forager (its gains were picked under log sensing):
  coupling ≈ 0 and only half the foods are eaten.
- **The in-run "memory" trace is mostly the world, not the workspace** (`probe_control.py`).
  Memoryless features of the current step alone recover the sensor difference from 5 s ago
  with R² 0.15 (log) / 0.60 (raw), against 0.22 / 0.79 from the reservoir state. The path is
  smooth, so the present predicts the recent past. The reservoir's small margin fits the
  ~1 s of real memory from Part A. Read the bottom rows of the paired figures with that in mind.

## What this means

Fading memory in these reservoirs is far too short for experience to carry across searches,
and none of the dials tried (leak, joint radius) fixes that. Whatever holds a pattern for tens
of seconds has to be a different kind of dynamics: persistent rather than fading, such as
attractors that the system stays in.
