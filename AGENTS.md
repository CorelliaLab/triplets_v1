# AGENTS.md: building on the reservoir triplets

You (an AI agent or a human) have been handed a research snapshot: reservoir models, embodied triplet agents, fourteen experiments with pre-registrations and verdicts, a browser simulation and a short paper. Nothing here is finished. The work paused so the approach could be rethought. Your job is to push it somewhere new, **starting from the v2 Ag₂S model**. This file tells you what exists, how it fits together, what's still open and what the house rules are.

## The idea in one paragraph

Put three small reservoirs in a two-wheeled body with no trained readout. Network A feels two chemical sensors, and networks B and C each drive one wheel through a fixed positive mix of their output electrodes. The three talk only through six links whose gains are the only thing that ever learns. The questions are whether such a triplet can climb a chemical gradient to food, whether a memristive substrate (simulated Ag₂S nanowire networks) can keep a lasting trace of what it sensed, and whether a local reward rule on the links can make it better at foraging. So far the answers are yes, yes, and sometimes.

## Repo map

| Path | What | Notes |
| --- | --- | --- |
| `rc_lab/models/ag2s_nwn_v2.py` | `Ag2SNWNv2`: level-driven junctions | **Start here.** Same wiring as v1 for a given seed |
| `rc_lab/models/ag2s_nwn.py` | `Ag2SNWN` v1: trend-driven junctions (inherited) | Kept unchanged so that old results reproduce. Unphysical (see below) |
| `rc_lab/models/esn.py` | Leaky echo state network | |
| `rc_lab/agents/chemotaxis.py` | `World`, `Body`, ESN `Triplet`, `Braitenberg`, `RandomWalk`, trial runners | |
| `rc_lab/agents/kick.py` | `Ag2STriplet`, `Ag2SAgent`, kick test | `model_version="v1"\|"v2"`, `link_mode="hard"\|"soft"`, `v_max` |
| `rc_lab/agents/link_learning.py` | Node perturbation (`NodePerturbation`), synchrony rule, `run_learning`, `warm_trial`, `warm_transfer` | |
| `rc_lab/agents/multifood.py`, `memory.py` | Five-food world, joint spectral radius, memory capacity | |
| `experiments/<name>/` | Pre-registration or predictions, scripts, `RESULTS.md`, `results/` | `.npz` run files are not included; scripts regenerate them |
| `experiments/perspective/` | Figures, paper numbers, sim export and parity checks | |
| `sims/triplet-forager.html` | Browser port of the confirmatory agent, v1/v2 switch | The core is in `<script id="core">`, the data in `<script id="data">` |
| `media/` | Video (one section per experiment: reset / trained / shuffled panels) and GIFs | Made by `experiments/perspective/make_video.py` from the Python agents |
| `notes/DEV_NOTES.md` | The research log, verbatim | Read the last four entries before touching the Ag₂S model |
| `paper/` | Perspective paper | `numbers.tex` is generated |

## The model (names match the code)

1. **Body** (`Body`): differential drive, wheelbase 0.2, `v_base` 0.5 and `v_max` 1.2 for the confirmatory agents, wheel lag `tau_m` 0.2 s. Two sensors 0.25 ahead at ±0.5 rad read log concentration minus an adapting baseline (`tau_adapt` 2 s). World: a 10×10 box, `lam` 1, eat radius 0.3.
2. **Triplet** (`Ag2STriplet`): three 20-wire networks (connectivity 0.3, 5 outputs, 1 ground). A has inputs `[sL, sR, A←B, A←C]`, B has `[B←A, B←C]` and C has `[C←A, C←B]`. Links (soft mode): `v_max * tanh(max(0, g_ij * w_ij·h_j) / v_max)`.
3. **Agent** (`Ag2SAgent`): sensors enter as `v_max * (0.5 + sensor_gain * s)`, clipped to [0, `v_max`]. Wheels: `2 * wL·h_B / v_max - 1`, and likewise `wR·h_C` for the right wheel. Confirmatory settings: `v_max=0.1`, soft links, `sensor_gain=6`, gains 4.
4. **Junctions, v1:** above `V_THRESH` (10 mV) a bridge grows by `sign(dv) * rate`, so only while voltage *rises*. ON requires a full bridge *and* ≥ 10 mV across it.
5. **Junctions, v2:** grow by `rate` while |v| > `v_set`, hold between `v_reset` and `v_set` (optional `tau_decay`), and dissolve a full bridge in `t_dissolve` s below `v_reset`. ON once full, and it stays ON until the bridge is below `on_hold * L_GAP`. Defaults: `v_set` 0.01, `v_reset` 0.001, `t_dissolve` 120, `on_hold` 0.5. The v2 test-bench re-run used `growth_rate=1e-11` and `v_set=0.05`.
6. **Learning** (`NodePerturbation`): each link gain jitters (OU noise `sigma_xi`, `tau_xi`), and `dg = eta * (r - r_bar) * e`, where `e` is a slow trace of the jitter and `r` is approach speed plus a meal pulse from the world. Gains are clipped to [`g_min`, `g_max`].
7. **Test** (`warm_trial`): 20 s of foraging toward a decoy, then the real food appears 3 units away. Success means reaching it within 60 s. Transfer is the success rate over 40 trials.

## House rules

- **Pre-register before you run.** Write `PREREGISTRATION.md` (hypotheses, statistics, pass bars) or `PREDICTIONS.md` in a new `experiments/<name>/` folder before any test seed runs. Tune on pilot wirings and test on fresh ones. Log protocol changes in the pre-registration's change log.
- **Always run a shuffled-reward control** for any learning claim. In-life meal counts have misled us more than once.
- **Every number in a `RESULTS.md` or the paper comes from a script** in the experiment's folder. No hand-edited figures.
- **Keep v1 reproducible.** Do not change `Ag2SNWN`; build on `Ag2SNWNv2` or add a v3. Do not reorder `rng` calls in constructors, because wirings would change.
- **Be honest about results.** Report failed pre-registrations as failures, then diagnose them. Every Ag₂S agent result so far is about the v1 model; say so.
- **The sim is a port, not the reference.** If you change agent or model code, update the `core` script in `sims/triplet-forager.html` to match, re-export the data, and re-run `parity.mjs`.
- **Placeholders** for human-only information are marked `TODO(author)`. Never invent names, affiliations or results. Keep the AI-credit statement accurate.

## Open questions (same list as the paper)

1. **Re-tune for v2.** Find the operating point where v2 triplets forage, using the test bench's drift efficiency as the target (`experiments/fingerprint/dyno.py`) so food success is never tuned on. Re-test the bench predictions on fresh wirings.
2. **Does the kick-test storage survive v2?**
3. **Does node perturbation learn on v2,** and beat shuffled reward on fresh wirings (the H2 that failed on v1)?
4. **What do v2's defaults do to behavior?** Sweep `t_dissolve`, `on_hold` vs `on_hold=None`, and `tau_decay`.
5. **Polarity (fix C):** signed filaments with bipolar links.
6. **Carry-over between searches:** find a task where substrate memory should help (a blinking or moving food) and test keep vs wipe.
7. **Where should learning live?** Junction-level plasticity instead of link gains.
8. **Hardware in the loop:** the cheapest way to put a real nanowire network in this loop.

## Suggested first tasks for an agent

- Run `python3 -m pytest -q`, then `python3 experiments/ag2s_v2_sanity/sanity.py`, and read `experiments/ag2s_steady_state/FINDINGS.md` §7.
- Re-run the kick test (`experiments/kick_test/run.py`) with `model_version="v2"` at `v_max=0.1` and report the memory index next to v1's (Q2).
- Write a pre-registration for Q1: a sweep over `v_max`, `growth_rate`, `v_set` and `sensor_gain` on wirings 0–7 scored by bench drift efficiency, with fresh wirings 64+ held out.
- Add an `on_hold` and `t_dissolve` control to the browser sim so the v2 defaults can be explored by eye.
