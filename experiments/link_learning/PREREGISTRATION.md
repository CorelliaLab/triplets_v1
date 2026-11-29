# Link learning — can the interconnect alone store a task?

Written 2026-11-21, before any run. Reservoirs are frozen (no neuron weights change). The
only things that change are the six inter-reservoir link gains of the ESN triplet. Task:
chemotaxis (single food, v0 world and body, log sensing).

## Common setup

- Test seeds: 0–7 (reservoir wiring + initial gains). Initial gains uniform in ±0.3.
  (We know from v0 that good gains exist at this scale; we say so.)
- **Pilot seeds 100–101 only** may be used to choose step sizes and time constants. Test seeds
  are run once, with whatever the pilot settled on, and nothing is re-tuned after.
- **Evaluation:** transfer success = fraction of 40 fresh trials (food at distance 3, 60 s,
  gains frozen) that reach food. Measured before and after learning. Random walk ≈ 0.05.

## Learner 1 — evolution strategy on the gains (outside optimiser, proof of concept)

Each iteration: perturb all six gains by δ ~ N(0, σ²); score g + δ and g − δ on the same 4
trials; move g along δ in proportion to the score difference. Score per trial = 1 + (time left)
/ 60 if the food is reached, else the fraction of the start distance closed. 60 iterations.

- **H1:** after > before, one-sided Wilcoxon signed-rank over the 8 seeds, p < 0.05.
- **H1b (bar):** median after ≥ 0.5.

## Learner 2 — online three-factor rule on the links (local, no outside optimiser)

Runs during behaviour, with no episodes and no evaluator. For each link i ← j:

- **Synchrony:** `c_ij` = cosine similarity between what j sends to i and i's new electrode
  state.
- **Eligibility:** `e_ij` = slow trace (τ_e) of `c_ij` minus its own slower running mean.
  These are synchrony *fluctuations*, so the system's own variability supplies exploration.
- **Third factor:** `r(t)` = how fast the agent is closing on the food (scaled), plus a pulse at
  each meal, minus its running mean. This is a signal from the world, i.e. a coach-supplied
  dopamine stand-in.
- **Update:** `dg_ij = η · (r − r̄) · e_ij`, gains clipped to ±1.5.

The agent lives 30 simulated minutes with food respawning (v0 curriculum), no energy or death.

- **H2:** after > before, one-sided Wilcoxon over the 8 seeds, p < 0.05.
- **H2c (the reward has to matter):** the same rule with `r` replaced by the same signal from a
  *different* seed's run (shuffled reward) should not improve. H2 counts only if
  real-reward improvement > shuffled-reward improvement, one-sided Wilcoxon, p < 0.05.

## What outcomes mean

- **H1 holds:** the interconnect can store a task-specific behaviour.
- **H2 holds (with H2c):** a local, physically plausible rule can write it there with nobody
  watching the internals. This is the result that matters.
- **H1 holds, H2 fails:** storage is possible; this local rule isn't the way to write it.
- **Both fail:** six gains are not enough storage at this scale, or the search is too hard.

## Change log

- **2026-11-21, before any test seed, after piloting on seeds 100–101:** the antithetic
  gradient-style ES did not improve on the pilots (score landscape is flat at chance with rare
  good pockets). Learner 1 is replaced by a (1 + 6) keep-the-best search: each iteration tries 6
  nearby gain vectors (σ = 0.15), scores each and the incumbent on the same 6 fresh trials,
  and keeps the best. 40 iterations. Pilots went 0.05 → 0.95 and 0.00 → 1.00. Hypotheses H1/H1b
  unchanged. It is still an outside optimiser.
- **2026-11-21, before any Learner 2 test seed, after piloting on seeds 100–103:**
  - Pilots at 30–60 min with η ≥ 0.05 made both local rules *worse* (gain drift from noisy
    reward). With small η over 4 simulated hours:
    - synchrony rule (η 0.01, τ_e 2 s): mean transfer 0.36 → 0.28, inconsistent across seeds;
    - **node perturbation** (each link jitters its own gain with OU noise ξ, σ = 0.05, τ = 1 s;
      e = slow trace of ξ; dg = η (r − r̄) e, η = 0.1): 0.36 → 1.00 on all four pilot seeds.
  - The test therefore runs **both** rules for 240 simulated minutes per seed:
    - **H2 (as registered):** synchrony rule, η 0.01, τ_e 2 s.
    - **H2′ (added now):** node-perturbation rule, η 0.1, σ_ξ 0.05.
    Each has the same after > before test and the same shuffled-reward control (reward series
    from seed (s + 1) mod 8's real run under the same rule). Holm correction across H2 and H2′.
  - Node perturbation is still local: each link needs only its own jitter and one global
    reward line.
