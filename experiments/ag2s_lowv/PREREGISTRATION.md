# Low-voltage Ag₂S link learning — can node perturbation lift a storing Ag₂S triplet toward 70–80%?

Written 2026-11-21, before any run in this regime.

## Setup

- Agent: `Ag2SAgent`, **soft link cap, v_max = 0.1 V** (the regime from the map), sensor gain 3,
  all six link gains starting at **4**. Gains clipped to [0, 8].
- Learner: node perturbation (as before): per-link OU jitter ξ, e = slow trace of ξ,
  dg = η (r − r̄) e, r = approach speed + meal pulse. One continuous 4-hour life, food
  respawning on the v0 curriculum (starts at distance 1.5, +0.25 per meal, up to 4).
- **Pilot wirings 100–103 only** to choose η and σ_ξ; test wirings 0–7 run once.
- Transfer: 40 fresh single-food trials (distance 3, 60 s, learning off).

## Hypotheses

- **H1:** transfer after > before, one-sided Wilcoxon over wirings 0–7, p < 0.05.
- **H2:** real > shuffled-reward improvement (reward series from wiring (s + 1) mod 8), one-sided
  Wilcoxon, p < 0.05. The rule passes only if both hold.
- **Target (descriptive, the user's bar):** how many wirings reach ≥ 0.70 transfer after
  learning.

## Also reported

- Frozen 1-hour life meals before/after (warm-state measure).
- Kick-test memory index at start vs learned gains (does storage survive?).
- Before/after trajectory figures on the same four trials for several wirings, including one
  shuffled-reward example.

## Change log

- **2026-11-21, after pilots on wirings 100–103, before any test wiring:** four settings piloted
  (mean transfer before → after): η 0.5 / σ 0.3: 0.10 → 0.25 (all four improved); η 2 / σ 0.3:
  0.10 → 0.00; η 0.2 / σ 0.3: 0.10 → 0.10; η 0.5 / σ 0.15: 0.10 → 0.06. **Fixed: η = 0.5, σ_ξ = 0.3.**
  The pilots suggest gains well below the 70–80% target are likely in 4 hours.
