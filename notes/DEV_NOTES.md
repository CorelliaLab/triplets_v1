# DEV_NOTES — rc-experiments

Institutional knowledge log. Append new entries as the project evolves.
Do **not** rewrite or delete existing entries.
This is not an onboarding doc — it records surprises, decisions, and lessons.

Format: `## YYYY-MM-DD — <short title>`, then terse bullets.

---

## 2026-11-10 — Founding decisions

- **No base class / ABC.** Reservoir types (ESN, Ag₂S NWN, future optical/spintronic) have
  heterogeneous physics and incompatible internal state. A shared ABC would either be trivially
  thin (just method stubs) or would impose friction on future exotic models. Informal interface
  by convention is sufficient; Python duck-typing handles the rest.

- **Blackbox reservoir philosophy.** Each model is a standalone module. It knows nothing about
  other models. The notebook and registry pattern are the composition layer — not inheritance.
  Future models are added by creating a file and registering it; no existing code changes.

- **Validation as notebook cell, not separate script.** The primary environment is Colab.
  Researchers run notebooks, not `pytest`. A failing assertion in Cell 9 surfaces inline,
  in context, next to the results. A separate `validate.py` would add friction without benefit
  at MVP stage. Revisit this in Stage 2 if headless CI is needed.

- **`/reference/` is read-only.** It contains code from a prior paper. Modifying it would make
  reproducibility of that paper's results dependent on our refactor quality. Treat it as an
  immutable source of truth. Adapt, don't copy verbatim — the new codebase has a different
  structure and the old code may have implicit assumptions tied to that paper's data pipeline.

- **Stage 3 netlist topology is deferred.** The design for graph-based multi-reservoir wiring
  requires knowing what Stage 1–2 models actually need from a topology layer. Building it now
  would be speculative. Stub comments (`# STAGE 3: netlist topology — not implemented`) mark
  extension points without constraining future design.

- **ipywidgets dropdowns are display-only.** Widget changes do not trigger re-execution.
  User runs "Run All" manually. This avoids partial-state bugs where a widget fires mid-run
  and re-executes expensive cells. Intentional simplicity for MVP.

## 2026-11-11 — Pre-build decisions (Q&A with user)

- **`REFERENCE_TOC.md` added** at repo root: full map of `/reference/`. Read it instead of
  re-exploring the directory.
- **Cell order:** validation is Cell 8, Drive export is Cell 9 (the CLAUDE.md table is correct;
  prose elsewhere that says otherwise is stale). A failed run never saves.
- **Save gate is the `ToggleButton` only.** No `SAVE_TO_DRIVE` flag. Primary device is a phone;
  nothing in the notebook should require typing.
- **Readout sees a configurable number of output channels**, default 5 (reference `LIESN` has
  `N_h=5`). User wants to compare e.g. 2 vs 10 outputs.
- **Ridge keeps its unregularised bias row.** Weight shape is `(n_features + 1, n_outputs)`,
  so VALIDATION.md step 05's stated shape `(n_reservoir, n_outputs)` is stale.
- **Input rectification for Ag₂S is external to the model**, as a visible step. Rationale
  (user): keeps the model honest to how physical hardware will be driven.
- **Class name is `Ag2SNWN`** (capital S — sulfide), not `Ag2sNWN` as written in CLAUDE.md.
- **Datasets present in the reference notebooks may be used in Stage 1**, even where ROADMAP
  lists them under Stage 2 (the roadmap was written without sight of `/reference/`). Data files
  are copied into `rc_lab/`; `/reference/` is never a runtime dependency.
- **VALIDATION.md has steps 01–06 only.** The Drive-export step was dropped deliberately;
  ROADMAP's "steps 01–07" is stale.
- **pytest and the validation cell are different things** (user): pytest checks the code was
  built correctly; the notebook validation cell is a runtime sanity check on each run.

## 2026-11-11 — Sprint plan, doc clean-up, I/O rule

- **CLAUDE.md "mandatory first task" now points at `REFERENCE_TOC.md` and `SPRINT.md`** instead
  of asking every session to re-explore `/reference/` (user request, to save tokens).
- **Work proceeds in pushed milestones** tracked in `SPRINT.md` (user request): a session that
  runs out of budget leaves a consistent repo, and the plan lives in the repo rather than in
  the session's memory.
- **Stale doc lines corrected** to match decisions already recorded above: `Ag2sNWN` →
  `Ag2SNWN`, validation = Cell 8 / export = Cell 9, toggle instead of `SAVE_TO_DRIVE`,
  "steps 01–07" → "01–06" (CLAUDE.md, ROADMAP.md, VALIDATION.md).
- **Model/trainer composition:** the model only produces electrode signals (`run`); the Run cell
  passes them to the selected trainer. Chosen because it mirrors hardware, where a device only
  yields measurements and training happens afterwards.
- **I/O mismatch rule: block the run, don't auto-adjust.** Only `model.n_inputs` must match the
  dataset's input width; the electrode count is free because the readout maps any number of
  electrodes to any number of targets. The check reads array shapes, so adding a dataset needs
  no extra bookkeeping.
- **Spot-check against `/reference/` lives in pytest**, not in notebook Cell 8, so `/reference/`
  is never needed at runtime in Colab.
- **Colab:** the notebook file is uploaded by hand (different Google login); it clones the repo
  using a GitHub token stored as a Colab secret. See `colab_installation.md`.

## 2026-11-11 — Models built; measured behaviour worth knowing

- **Both models reproduce the reference outputs** for equal parameters and seed, with and
  without noise (`tests/test_esn.py`, `tests/test_ag2s_nwn.py`). This holds because the random
  draw order was kept identical; do not reorder the `rng` calls in either constructor or step.
- **Ag₂S is vectorised over the junction list** instead of the reference's Python double
  loops. About 0.8 s for 6200 steps at 20 wires. `L` and `G` are exposed as matrix properties
  built from per-edge vectors (`_L`, `_G`).
- **Default `n_outputs` is 5 for both models** (user decision). Reference Ag₂S default was 3.
- **ESN with 5 electrodes does not meet VALIDATION.md's "NRMSE < 0.1 on Mackey-Glass".**
  Measured test NRMSE, defaults otherwise: 2 electrodes 0.139, 5 → 0.113, 10 → 0.059,
  50 → 0.009, 200 (full view) → 0.007. The < 0.1 figure assumes a readout that sees the whole
  reservoir. For scale, "predict no change" scores 0.146.
- **Ag₂S is a weak reservoir at reference settings.** Mackey-Glass NRMSE 0.53 (worse than the
  0.146 no-change baseline), NARMA-10 0.95, Lorenz 0.53, sunspot 0.36. Consistent with
  `reference/build_notes.md` (almost no linear memory). Likely cause, by arithmetic: at 0.3 V a
  bridge grows `growth_rate * exp(BETA * V) * dt` ≈ 2e-8 m per step, over ten times the whole
  gap `L_GAP` = 1.53e-9 m, so junctions flip fully ON/OFF in a single step and hold no graded
  memory. Tuning `growth_rate` / `dt` / input voltage is a physics question left to the user.
- **Reference process noise is far larger than the bridge gap.** `sigma_process=0.01` (the
  reference `RECOMMENDED_PARAMS`) adds noise of std `0.01 * dt` = 1e-4 m per step to a length
  clipped to 1.53e-9 m, which turns every junction into a coin flip. rc_lab defaults it to 0
  and the widget range tops out at 1e-6. Not changed in `/reference/` (read-only).
- **`predict` continues from the state `fit` left behind** (no reset), because test data
  follows training data in time. Calling `predict` twice in a row therefore gives different
  results; call `fit` again first.

## 2026-11-11 — Notebook and export behaviour

- **"Run All" re-creates every widget**, which on its own would reset each dropdown and
  slider to its default just before the run. `rc_lab/ui.py` keeps selections in a
  module-level `_STATE` dict and restores them, so choices survive Run All within a session.
  Consequence: do not `importlib.reload(rc_lab.ui)` in the notebook. A fresh runtime starts
  from schema defaults.
- **Save toggle works as "tap, then re-run Cell 9".** The snippet in CLAUDE.md alone cannot
  work: re-running the cell re-creates the toggle as off. The toggle's state is therefore
  remembered against the run's `RUN_ID`. Tapping arms it for the run on screen only; a new
  run disarms it, and one tap saves once. Exporting from inside the tap callback was rejected
  because the Drive permission prompt may not work from a widget callback in Colab.
- **Input conditioning selector sits in Cell 3** with the dataset, keeping the notebook at
  exactly nine code cells.
- **`param_schema()` gained optional keys** `min`, `max`, `step`, `log`, `options` so the
  notebook renders sliders and dropdowns rather than text boxes (phone use). `type`,
  `default`, `description` are unchanged. `tests/test_schema.py` enforces the contract and
  that defaults equal the `__init__` defaults.
- **Parameter descriptions are shown as a caption above each widget**, not as a tooltip:
  there is no hover on a phone.
- **No `pyproject.toml`.** The notebook adds the cloned repo to `sys.path`; nothing is
  pip-installed. `pytest.ini` restricts collection to `tests/` (the reference tests need
  matplotlib and are not ours to run).
- **Not verified in Colab itself.** The notebook is executed headlessly by
  `tests/test_notebook.py`; token-based clone, phone rendering and the Drive mount are
  untested until the user runs it there.
- **The notebook was generated by a throwaway script**; `notebooks/rc_experiments.ipynb` is
  the source of truth and is edited directly from here on.

## 2026-11-12 — Colab clone failed on first real test

- **Symptom (user, in Colab):** Cell 1 raised `fatal: could not read Password for
  'https://***@github.com'` even though the `GITHUB_TOKEN` secret was read.
- **Cause:** the clone URL was `https://<token>@github.com/...`, which gives git the token as
  a *user name* only; git then tries to prompt for a password and there is no terminal.
- **Fix:** URL is now `https://x-access-token:<token>@github.com/...` (token in the password
  slot), the token is stripped of stray whitespace, and `GIT_TERMINAL_PROMPT=0` makes any
  future auth failure report immediately instead of trying to prompt.
- **Not verifiable outside Colab** (needs a real token); this path has no automated test.

## 2026-11-21 — Chemotaxis v0 (reservoir triplet, exploratory)

- **Added at the user's explicit request:** `rc_lab/agents/chemotaxis.py`,
  `tests/test_chemotaxis.py`, `experiments/chemotaxis_v0/` (pre-registration, run script,
  diagnostics, results). Branch `chemotaxis-v0`.
- **Stage guardrail:** this wires three `ESN` instances together by hand inside one class. It is
  not a general netlist or graph layer, and Stage 3 is still unimplemented. A future netlist
  design should treat this code as a use case, not as a foundation.
- **Stage 1 code untouched.** The triplet steps each ESN with `esn_step`, which uses the ESN's
  own matrices; `tests/test_chemotaxis.py` checks it matches `ESN.run` exactly.
- **Result:** pre-registered hypotheses failed; exploratory work shows good gain settings exist
  but the v0 rule never finds them. See `experiments/chemotaxis_v0/RESULTS.md`.
- **Environment note:** plotly was not installed in this session (no network), so
  `tests/test_ui.py`, `tests/test_notebook.py` and other plotly-dependent tests were not run here.

## 2026-11-21 — Chemotaxis v1 (five foods, memory in dynamics only)

- Added `rc_lab/agents/multifood.py` (multi-food world, `joint_matrix` / `joint_radius` /
  `set_joint_radius`), `tests/test_multifood.py`, `experiments/chemotaxis_v1/`.
- `joint_matrix` linearises the whole triplet at rest; a test checks it against one real step
  with the bias removed (the bias moves the actual operating point away from rest, so the radius
  is approximate for the running system).
- Result: pre-registered test mostly untestable (too few seeds forage at the target radii);
  fallback shows good foragers but keep = wipe. See `experiments/chemotaxis_v1/RESULTS.md`.
- Directness metric measures to the food's centre, but eating happens at 0.3 from it, so a
  straight approach scores slightly above 1. Left as pre-registered.

## 2026-11-21 — Chemotaxis v2 (memory curves paired with behaviour)

- Added `rc_lab/agents/memory.py` (linear MC per the user's toolkit paper, §3.4; rolling
  correlation), `Body(sensing="log"|"raw")`, `run_multifood(..., record_state=True)`,
  `tests/test_memory.py`, `experiments/chemotaxis_v2/`.
- The MC probe standardises states before ridge. With slow leaks, states vary by ~0.006, so an
  unscaled penalty could have hidden memory. Checked: it doesn't change the result.
- The in-run memory metric is confounded by world smoothness; `probe_control.py` quantifies
  this. Don't read the paired figures' memory rows as pure memory.

## 2026-11-21 — Kick test (persistent states after sensory history)

- Added `rc_lab/agents/kick.py` (`Ag2STriplet`, `ESNTripletKick`, `histories`, `kick_test`),
  `tests/test_kick.py`, `experiments/kick_test/`.
- `Ag2STriplet` couples three `Ag2SNWN` instances by hand (link voltage = loop gain × weighted
  mean of the sender's electrodes, clipped to [0, 1] V). Still not a netlist (Stage 3).
- Found: Ag2S triplets at loop gain >= 3 hold history-dependent lasting states on 3/4 wirings;
  ESN triplets never do. Mechanism (ON junctions held by circulating voltage) is a hypothesis,
  not yet checked. See `experiments/kick_test/RESULTS.md`.
- `verify_ag2s.py` takes ~10 min (12 configs × 24 runs × 310 s of simulated time).

## 2026-11-21 — Ag2S agent

- Added `Ag2SAgent` to `rc_lab/agents/kick.py`, `experiments/ag2s_agent/` (pre-registration,
  search, diagnosis, results). Pre-registered outcome: no foragers; step 2 not run.
- Diagnosis: links saturate at the storage-capable gains and sensors stop mattering.

## 2026-11-21 — Link learning (only inter-reservoir gains change)

- Added `rc_lab/agents/link_learning.py` (`trial_score`, `transfer_success`, `es_train`,
  `elitist_train`, `ThreeFactorTriplet` with modes sync/perturb, `run_learning`),
  `tests/test_link_learning.py`, `experiments/link_learning/`.
- Outcome: keep-the-best search and the node-perturbation rule both pass their pre-registered
  tests; the synchrony rule fails and actively unlearns. Protocol changes are logged in the
  experiment's pre-registration change log.
- Runtime: learner 1 ~2 min/seed; learner 2 ~35 s per 4 simulated hours.

## 2026-11-21 — Ag2S link learning

- `Ag2STriplet` gained per-link gains (`link_gains`) and `input_noise`; `Ag2SAgent.g` exposes
  the effective per-link gains. `NodePerturbation` wraps any controller with a `.g` vector.
  `frozen_life_meals` measures warm-state performance.
- Pre-registered node-perturbation test on Ag2S failed (see experiments/ag2s_links/RESULTS.md);
  the likely cause is links pinned at the 1 V rail, leaving no gradient. Desync rule (ESN) also
  failed.

## 2026-11-21 — Ag2S storage-learnability map

- `Ag2STriplet(link_mode="hard"|"soft", v_max=...)`; `Ag2SAgent` now scales sensors and motors
  by `v_max` (defaults reproduce earlier results exactly at v_max = 1, hard).
- Found: the Ag2S model's junction threshold is 0.01 V; earlier experiments drove it at 0.5–1 V.
  At 0.1 V the triplet stores far more and forages better. See experiments/ag2s_map/RESULTS.md.

## 2026-11-21 — Low-voltage Ag2S link learning

- `experiments/ag2s_lowv/` (pre-registration with pilot log, runner, analysis, three-row
  trajectory figures). Node perturbation passes narrowly on Ag2S at 0.1 V soft cap
  (0.04 -> 0.16 vs shuffled 0.075); no wiring reaches 0.7.

## 2026-11-22 — Confirmatory run (fresh wirings 8-15)

- `run_learning(..., body_kw=)`, `warm_trial`, `warm_transfer` added to link_learning.py.
- Result: warm transfer untrained 0.31 / real 0.49 / shuffled 0.33; H1 passes, H2 fails. See
  experiments/ag2s_confirm/RESULTS.md.

## 2026-11-22 — Ag2S bridges grow on the sign of dV, so input noise stops warm-up (experiments/fingerprint)

In `Ag2SNWN.step`, a junction above threshold grows by `sign(dv) * rate`, where `dv` is the change
in junction voltage since the last step. A constant input leaves bridges unchanged, and any
per-step input noise larger than the true step-to-step change (about 2 mV in closed-loop
foraging) randomizes the sign, so bridges random-walk instead of growing. Consequence for the
fingerprint work: open-loop baselines must be smooth like the body's motion, and noise is put on
the readout, not the inputs. Worth checking against real Ag2S physics before relying on it.

## 2026-11-22 — Ag2S growth rule is not physical under steady voltage (see experiments/ag2s_steady_state/FINDINGS.md)

Follow-up to the entry above. Checked against the literature: real Ag2S switches turn on under
steady bias (switching time falls exponentially with voltage), and standard nanowire-network
models grow filaments whenever |V| > V_set. Our rule (inherited from the PRC Toolkit) grows only
on rising voltage, so steady 50 mV grows 0% of junctions in 60 s versus ~11% under a
level-driven rule. Also, the ON state is gated on junction voltage, which causes step-to-step
flicker. FINDINGS.md gives the fixes (A: level-driven, B: ON depends on L only, C: polarity) and
a procedure. Nothing changed in the model yet; all Ag2S agent results are results about the
current rule.

## 2026-11-22 — Ag2SNWNv2 added (level-driven bridges); v1 archived

- v1 (`Ag2SNWN`) is unchanged and still pinned to the reference by tests/test_ag2s_nwn.py. The last
  commit with only v1 is on branch `archive/ag2s-v1` (tag pushes were refused by the session
  proxy, so a branch marks it instead).
- v2 (`Ag2SNWNv2`, registry key `ag2s_nwn_v2`): fixes A (grow while |V| > v_set, hold, decay below
  v_reset) and B (ON iff the bridge spans the gap), optional `tau_decay` in the hold band. Same
  wiring as v1 for a given seed. `Ag2STriplet(model_version="v2", model_kw={...})` selects it;
  default stays "v1" so old experiments reproduce.
- Open modelling questions found in experiments/ag2s_v2_sanity: (1) after input drops to 0, v2
  clears all bridges in ~1.5 s (b_decay = 10 x base rate), i.e. very short memory; (2) a completed
  bridge shorts its own junction below v_reset and decays, so ON junctions still flicker, at a
  slower rhythm than v1. Both need a decision before re-tuning.

## 2026-11-22 — v2 defaults decided

With the user: undriven bridges dissolve slowly (t_dissolve = 120 s, heuristic from the Kuncic
2018 figure), and ON junctions stay ON until the bridge shrinks below half the gap
(on_hold = 0.5), which keeps network conductance for over a minute after input stops.
on_hold=None (exact cutoff, heavy flicker, conductance memory lost in seconds) stays available
and is documented in the class docstring and experiments/ag2s_steady_state/FINDINGS.md §7.
