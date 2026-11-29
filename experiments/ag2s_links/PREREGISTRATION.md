# Ag₂S link learning — can node perturbation make a storing Ag₂S triplet forage?

Written 2026-11-21, before any run.

## Setup

- Agent: `Ag2SAgent` (three 20-wire Ag₂S networks, sensors → A as 0.5 V ± 3·signal, wheels
  from fixed positive maps of B and C), now with **six separate link gains**: link i ← j voltage
  = clip(g_ij · w_ij·h_j, 0, 1 V). Gains clipped to [0, 8].
- **Start in the storage regime:** all six gains = 4 (where the kick test found lasting states
  and the sensors were drowned out).
- Learner: node perturbation, the rule that passed on ESN. Each link jitters its own gain (OU
  noise ξ); e = slow trace of ξ; dg = η (r − r̄) e. Reward r = approach speed + meal pulse (the
  coach's signal). One continuous life of 4 simulated hours, food respawning (v0 curriculum).
- Test wirings: 0–7. **Pilot wirings 100–103 only** to choose η and σ_ξ; test wirings run once.
- Transfer: 40 fresh single-food trials (distance 3, 60 s, learning off).

## Hypotheses

- **H1:** transfer after > before, one-sided Wilcoxon over 8 wirings, p < 0.05.
- **H2:** real reward beats shuffled reward (reward series from wiring (s + 1) mod 8),
  improvement real > shuffled, one-sided Wilcoxon, p < 0.05. The rule passes only if both hold.
- **H3 (storage survives learning):** kick-test memory index (between/within-history distance
  after 60 s of silence) with the learned gains. Descriptive: reported per wiring next to the
  starting gains' index. The interesting outcome is learned agents that forage *and* keep an
  index > 3.

## Exploratory (no tests)

- **Input noise:** Gaussian noise (σ = 0.02 and 0.1 V) on every Ag₂S input electrode, gains
  fixed at 4, no learning. Does noise alone change transfer?
- **Desynchronisation reward:** the ESN synchrony rule with the sign flipped, on ESN pilot
  seeds 100–103 only.
- **Learned gain pattern:** which links went up or down. Hypothesis from the earlier
  discussion: storage loops (B↔C) stay strong while links touching A weaken.

## Figures

Before/after trajectory figures on the same four trials for a few wirings; learning curves;
learned gains per link.

## Change log

- **2026-11-21, after pilots on wirings 100–103, before any test wiring:**
  - Settings fixed from the pilot: η = 0.5, σ_ξ = 0.3 (vs η 2, σ 0.5, which drifted more).
  - Pilot evidence was weak: transfer 0.01 → 0.11 (mean of 4). Wiring 100 rose 3 → 42 meals/h
    during life, but its learned gains gave only 0.20 cold-start transfer (start gains 0.05) and
    no gain in a frozen 1-hour life. Gain jitter itself did not help foraging.
  - Added secondary measure, reported but not tested: **frozen-life meals** (meals in 1 hour of
    continuous life, gains frozen, no jitter, 3 lives) at start vs learned gains. It catches any
    benefit from carrying state between meals, which cold-start transfer cannot.
  - Also reported: meals per hour *during* learning (online adaptation), real vs shuffled.
