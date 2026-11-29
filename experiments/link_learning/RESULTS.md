# Link learning — results (2026-11-21)

**The interconnect alone can store a task, and a local rule can write it there.** With the
three ESN reservoirs frozen and only the six link gains changing:

| Learner | Mean transfer before → after (8 test seeds) | Control | Pre-registered test |
|---|---|---|---|
| 1. Keep-the-best search (outside optimiser) | 0.23 → 0.90 (median 0.99) | — | after > before p = 0.004; median ≥ 0.5 ✓ |
| 2′. Node perturbation (local, online) | 0.23 → 0.70 | shuffled reward: 0.10 | after > before p = 0.008; real > shuffled p = 0.008; Holm 0.016 ✓ |
| 2. Synchrony rule (local, online) | 0.23 → 0.05 | shuffled reward: 0.20 | fails (p = 1.0 both) |

Random walk ≈ 0.05. Figure: `results/link_learning.png`.

## Details

- **Learner 1:** 7 of 8 seeds ended ≥ 0.85; seed 5 stayed at 0.07.
- **Node perturbation:** each link jitters its own gain slightly (σ 0.05, τ 1 s); a slow trace of
  that jitter times a global reward signal (approach speed + meal pulse, minus its running
  mean) moves the gain, η = 0.1, over 4 simulated hours of continuous life. 6 of 8 seeds rose to
  ≥ 0.65; seed 6 never ate (no reward, so nothing to learn from), and seed 7 reached 0.17. Median
  meals per hour climbed 10 → 40 → 49 → 64 over the four hours; with shuffled reward it stayed flat
  at ~5.
- **Synchrony rule:** with real reward it ended *worse* than with shuffled reward and destroyed
  good starting behaviour (seed 0: 0.97 → 0.42; seed 2: 0.82 → 0). So synchrony fluctuations on a
  link carry information about reward, but in the wrong direction for this rule's sign. Whether
  rewarding *desynchronisation* would learn is an open, untested question.

## Protocol notes (see the change log in PREREGISTRATION.md)

- Learner 1's algorithm was switched from gradient ES to keep-the-best after pilots, before any
  test seed.
- Node perturbation was added as H2′ after pilots on seeds 100–103, before any Learner 2 test
  seed. All step sizes came from the pilot seeds; test seeds were run once.
- Node perturbation needs a reward signal from the world (approach speed + meal). That is the
  coach's role: it never sees or touches the reservoirs.

## Trajectories (`plot_trajectories.py` → `results/traj_esn_seed3.png`, `traj_esn_seed5.png`)

Seed 3 (transfer 0.05 → 1.00): before learning it drives straight into a wall whatever the food's
position. After, it zigzags in a casting search and reaches the food in all four trials. The
main change is the sensory-to-right-motor link C←A, −0.12 → −0.52.
