# Ag₂S storage–learnability map (descriptive, predictions written first)

Written 2026-11-21, before running.

## Why

Node perturbation failed on Ag₂S, probably because the links sat at their 1 V cap ~70% of the
time, so small gain changes changed nothing (no slope to climb). But the cap may also be what
creates the stored states. Before trying to learn again: is there a setting with **both**
storage and a gain that matters?

## Model detail noticed while setting up

The Ag₂S junction threshold is 0.01 V and bridge growth scales as exp(32.9·V). Our inputs and
links run at 0.5–1 V, 50–100× threshold. So junctions may be pinned ON by the physics itself,
independent of the link cap. The map therefore also includes a **low voltage scale**.

## Settings

- **Link shape × voltage scale `v_max`:** hard cap at 0.1, 1 and 2 V; soft cap
  `v_max · tanh(x / v_max)` at 0.1 and 1 V. The sensor voltage scales with `v_max`
  (`v_max · (0.5 + 3·signal)`, clipped to [0, v_max]), and kick-test histories use 0.5 · v_max.
- **Uniform link gain:** 1, 2, 4, 6.
- **Wirings 200, 201, 202** (new; test wirings 0–7 stay clean for the learning run).

## Measured at each point

1. **Storage:** kick-test memory index (between/within-history distance after 60 s silence),
   plus whether the state is active (not back at rest).
2. **Learnability (slope):** mean |score(g + δ) − score(g − δ)| / 2 over 3 random directions δ
   (each link ±10% of its gain), 8 common trials each. Score = the continuous trial score
   (1 + time left / 60 if reached, else distance fraction closed). Bigger = small gain changes
   matter.
3. **Pinned fraction:** share of link evaluations at ≥ 99.9% of the cap (soft: tanh > 0.95).
4. **Baseline foraging:** mean trial score at that point.

## Predictions

- **User's hypothesis (cap = memory capacity):** a higher cap (2 V vs 1 V) gives more storage
  *and* a bigger slope.
- **Claude's hypothesis (saturation creates storage):** a higher cap gives a bigger slope but less
  storage at the same gain. Both together, if anywhere, only at higher gain.
- **Low voltage scale (0.1 V):** junctions no longer pinned, so the slope is bigger. Storage is
  unknown; nobody is predicting it.
- **The question that decides the next step:** does any point have memory index > 3 *and* a slope
  clearly above the 1 V-hard, gain-4 setting where learning failed?
