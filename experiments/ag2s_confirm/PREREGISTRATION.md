# Confirmatory run: low-voltage Ag₂S, tuned sensing and speed, fresh wirings

Written 2026-11-22, before any run on these wirings.

## Why fresh wirings

Sensor gain 6 and wheel speed ×2 were chosen by looking at wirings 0–7 (4-trial salvos in
`experiments/ag2s_warm/`). Testing on those wirings would reuse the data that picked the
settings. This run uses **wirings 8–15**, never looked at before.

## Setup (all fixed now)

- Agent: `Ag2SAgent`, soft link cap 0.1 V, **sensor gain 6**, all six link gains starting at 4,
  gains clipped to [0, 8].
- Body: **both wheel-speed settings ×2** (v_base 0.5, v_max 1.2), used during learning and
  testing.
- Learner: node perturbation, η 0.5, σ_ξ 0.3 (from the earlier low-voltage pilots), one continuous
  4-hour life, food respawning on the v0 curriculum.
- Arms per wiring: **untrained** (gains 4), **real reward**, **shuffled reward** (reward series
  from wiring 8 + ((s − 8 + 1) mod 8)).

## Tests (40 fresh trials each, food at distance 3, 60 s, learning off)

- **Warm transfer (primary):** before each trial, the agent forages 20 s toward a decoy food,
  then the real food appears at distance 3 from wherever it is, with nothing reset.
- **Cold transfer (secondary):** the agent starts from rest, as in earlier experiments.

## Hypotheses

- **H1:** warm transfer real > untrained, one-sided Wilcoxon over the 8 wirings, p < 0.05.
- **H2:** warm transfer real > shuffled, one-sided Wilcoxon, p < 0.05. Learning counts only if
  both hold.
- **Bar (descriptive, the user's):** mean warm transfer after real-reward learning ≥ 0.5.
- Also reported: the same comparisons for cold transfer, storage (kick memory index) at
  untrained vs learned gains, and how many wirings exceed 0.7.

## Figures

Three rows (untrained, real, shuffled) × 4 warm trials for several wirings.

## Change log

(none yet)
