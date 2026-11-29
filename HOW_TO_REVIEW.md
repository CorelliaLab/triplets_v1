# HOW_TO_REVIEW.md

Optional advice for reviewing this perspective, whether you are an agent or a human. Follow it or ignore it.

## Orient in ten minutes

1. Read `README.md`, then the paper's Table 1 (the arc) and Section 5 (the v2 update).
2. Run `python3 -m pytest -q` (about 10 s).
3. Run `python3 experiments/perspective/parity_reference.py && node experiments/perspective/parity.mjs` (about 1 min) to check that the browser sim matches Python.

## Claims vs evidence

| Claim (paper) | Source |
| --- | --- |
| Best of 40 random ESN gain settings reaches food 88–100%; 0–17% without sensors | `experiments/chemotaxis_v0/RESULTS.md` (`diag3.py`, `diag4.py`) |
| ESN memory ≈ 1 s; keep = wipe | `experiments/chemotaxis_v1/RESULTS.md`, `chemotaxis_v2/RESULTS.md` |
| Ag₂S lasting states at loop gain ≥ 3, unchanged 60 s → 5 min on 3/4 wirings (Fig. kick) | `experiments/kick_test/RESULTS.md` (`run.py`, `verify_ag2s.py`, `plot.py`) |
| Links pinned 71–76%; best Ag₂S agent 0.23 | `experiments/ag2s_agent/RESULTS.md` |
| ESN link learning 0.23 → 0.90 / 0.70 vs 0.10 shuffled | `experiments/link_learning/RESULTS.md` |
| Ag₂S at 1 V does not learn (0.125 → 0.131) | `experiments/ag2s_links/RESULTS.md` |
| 0.1 V: storage ×10–100, agents 0.38–0.50 | `experiments/ag2s_map/RESULTS.md` |
| Low-voltage learning 0.04 → 0.16 vs 0.075 | `experiments/ag2s_lowv/RESULTS.md` |
| Confirmatory 0.31 / 0.49 / 0.33; H1 p = 0.027, H2 p = 0.13 (Fig. confirm) | `experiments/ag2s_confirm/RESULTS.md`; per-wiring values in `results/confirm_summary.json` (extracted from the run's `.npz` by `extract_learned_gains.py`) |
| Test bench ρ = +0.73 (n = 16), pre-registered ρ = +0.70, p = 0.001 | `experiments/fingerprint/RESULTS.md`, `PREDICTIONS.md` |
| v1 grows bridges only on rising voltage | `experiments/ag2s_steady_state/FINDINGS.md`, `demo.py` |
| v1 vs v2 bridge numbers (Fig. v1_v2) | `experiments/perspective/figures.py` → `results/v1_v2_bridges.json` → `paper_numbers.py` |
| v2 re-run: success 0.33 → 0.16, all four bench predictions fail, blind control 0.091 | `experiments/fingerprint/RESULTS_v2.md` (`v2_rerun.py`, `blind_control.py`) |
| Sim reproduces Python on v1; same agents on v2 (Fig. v2_rates) | `experiments/perspective/sim_rates.mjs` → `results/sim_rates_v{1,2}.json` |

## Paper ↔ code

| Paper | Code |
| --- | --- |
| Eq. 1 (link voltage) | `Ag2STriplet.step`, soft branch (`rc_lab/agents/kick.py`) |
| Table 2, v1 column | `Ag2SNWN.step` (`rc_lab/models/ag2s_nwn.py`) |
| Table 2, v2 column | `Ag2SNWNv2.step` (`rc_lab/models/ag2s_nwn_v2.py`) |
| Sensors and wheels | `Ag2SAgent.act`, `Body.observe`, `Body.step` |
| Node perturbation | `NodePerturbation` (`rc_lab/agents/link_learning.py`) |
| Warm test | `warm_trial`, `warm_transfer` |

## Known soft spots

- **All Ag₂S agent results use v1,** a model we now consider unphysical. They are results about the model, not about Ag₂S.
- **Small samples.** Most claims rest on 8–32 wirings. H2 of the confirmatory run failed. The time-to-food result (p = 0.039) was chosen after seeing the data.
- **v2's defaults are heuristics.** `t_dissolve` = 120 s and `on_hold` = 0.5 were chosen by eye against published simulations, not fitted to a device.
- **The v2 re-run used v1-tuned settings.** That v2 agents do worse at those settings says little about v2 agents in general.
- **The sim's v1 mode is only statistically faithful.** v1 trials are sensitive at rounding level (bridge growth follows the sign of tiny voltage changes). In one parity case the JS port departs from Python after 7 s, although a 1e-12 rad heading nudge does not move Python on that case. The JS solver's rounding (about 1e-9 in motor commands) is larger than that nudge. Success rates over 320 trials match (0.31/0.52/0.34 vs 0.31/0.49/0.33). v2 matches step by step over whole trials.
- **The video shows example trials, not typical ones.** Each section shows the first trial seed (counting up from 100) on which the trained agent reaches the food, and all three panels use that seed. Read the 40-trial success rates printed under the panels, not the single trial. The ESN section's gains come from re-running seed 3 (`experiments/link_learning/rerun_seed3_gains.py`), which reproduces the original 0.05 / 1.00 / 0.00. The Ag₂S sections use the gains stored in the original run files.
- **Excluded files.** The `.npz` run files (about 110 MB) are not in this repo. Trajectory figures and some analyses need them; re-run the experiment's `run.py` to regenerate them.
- **The fingerprint notes doc** (`behavioral-fingerprinting-notes.md`), referenced in `experiments/fingerprint/`, lived outside the repository and is not included.

## Reporting format

One finding per item: severity (blocker / major / minor), location (file:line or paper section), the claim, the evidence, and a suggested fix.

## Please don't

Edit `TODO(author)` or credit fields, hand-edit results or figures, change `Ag2SNWN` (v1), or fork the model logic into a second implementation without updating the parity check.
