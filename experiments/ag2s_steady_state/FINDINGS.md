# Ag₂S bridge growth under steady voltage: what, where, why, and how to fix

*2026-11-22. Applies to the PRC Toolkit (`prc_toolkit/dut/ag2s_nwn.py`, design notes
`prompts/00b_ag2s_nwn.md`) and to its port in rc_lab (`rc_lab/models/ag2s_nwn.py`).
Demo: `experiments/ag2s_steady_state/demo.py` → `results/demo.png`.*

## Summary

The simulated Ag₂S network grows a bridge only while the voltage across its junction is
**rising**. A steady voltage, however large, leaves bridges frozen. Real Ag₂S atomic switches do
the opposite: a steady bias above threshold is exactly what makes them switch on. The rule is
therefore not physical, and it quietly shapes everything built on the model.

A second, smaller issue: a junction counts as ON only while its own voltage is above threshold,
which makes ON junctions flicker on and off every step.

## 1. What

Bridge update per junction per step, in both codebases:

| Junction voltage | Current rule | Real device (literature) |
|---|---|---|
| below threshold | shrink | shrink / decay |
| above threshold, **rising** | grow | grow |
| above threshold, **steady** | **no change (frozen)** | **grow** (switches on) |
| above threshold, **falling** | **shrink** | grow (still above threshold) |

Measured on 20-wire networks (5 seeds, 60 s, dt = 0.05 s; `demo.py`):

| Input | Current rule: junctions ON | Level-driven rule: junctions ON |
|---|---|---|
| steady 50 mV | **0.0%** (bridges at 0.1% of gap) | 10.9% |
| 50 mV + 2 mV jitter | **0.0%** | 10.9% |
| slow ramp 0 → 100 mV | 12.6% | 31.9% |
| zero | 0% | 0% |

Under the current rule, jitter makes bridges step forward and back at random, so they never
build. Only steadily rising voltages grow them.

## 2. Where

- PRC Toolkit `prc_toolkit/dut/ag2s_nwn.py`, `step()`, "Step 4: update bridge lengths — signed
  bidirectional dynamics": the `elif dV_junc > 0 / < 0 / else 0` branch.
- Design notes `prompts/00b_ag2s_nwn.md`, "Step 4" and "Known limitations → Direction detection
  at steady state". The notes state that "a DC steady state has no ion migration — this is
  physically correct".
- rc_lab `rc_lab/models/ag2s_nwn.py`, `Ag2SNWN.step()`: `dl = np.where(v_j < V_THRESH, -rate,
  np.sign(dv) * rate)`. This is a faithful vectorized port, so rc_lab inherits the issue, and
  `tests/test_ag2s_nwn.py` pins it to the reference outputs.
- Issue 2, the ON condition, is in the same places:
  `G = G_ON if (L >= L_GAP) and (V_junc >= V_THRESH) else G_OFF`.

## 3. Why it's wrong

- **Steady bias switches real devices on.** In Ag₂S atomic switches, raising the bias voltage
  shortens the switching time exponentially (Nayak et al., the toolkit's "Nayak2011"). Theory for gap-type
  Ag–Ag₂S–Pt switches computes switching times under different *DC* voltages, again falling
  exponentially with voltage. The driving force for Ag⁺ reduction and bridge growth is the bias
  itself, not its rate of change.
- **The standard network model is level-driven.** The clearest written-out version I found is
  Appendix A of Baccetti, Zhu, Kuncic & Caravelli (arXiv:2310.09530, 2023). The filament grows at
  a rate proportional to (|V| − V_set) above V_set, holds between V_reset and V_set, and decays
  below V_reset. Their values are V_set = 10 mV, V_reset = 1 mV, b = 10. Under constant voltage
  above V_set it grows until the junction switches on (my reading of the equations, not stated in
  the text). They cite the model to earlier Kuncic-group papers (Hochstetter et al. 2021; Zhu et
  al. 2021; Kuncic et al. 2020) and to the threshold-memristor networks of Pershin, Slipko &
  Di Ventra (2013). I have not read those earlier papers directly. A reviewer of Hochstetter
  2021 asked for a more transparent mathematical form of the update, so its write-up there may
  be sparse.
- **Ag₂S bridges decay spontaneously when drive is weak.** Ohno et al. (2011) used this to show
  short-term plasticity and long-term potentiation in single Ag₂S switches. Memory comes from
  growth under stimulation competing with spontaneous decay, not from voltage trends.
- **Where the design went astray.** The notes reason that the *trend* of junction voltage
  "determines which way ions drift". In a gap-type switch, the direction of ion drift is set by
  the *polarity* of the voltage (which electrode is positive), and the speed by its *size*.
  Mapping "polarity" onto "rising vs falling" turned a level-driven process into a
  derivative-driven one.

**Issue 2.** A bridge that spans the gap conducts because it physically exists, whatever the
voltage across it. Gating ON on `V_junc >= V_THRESH` collapses the junction voltage the moment
it conducts, switches it OFF, and the voltage jumps back. The result is step-to-step flicker,
visible in `demo.png` and in the fingerprint warm-up plots.

## 4. Consequences in rc_lab (why this matters for the triplet work)

- **"Warm-up needs motion."** Sitting still with neutral sensors did not warm the agent
  (`experiments/ag2s_warm/NOTES.md`). Under the current rule that's built in, since constant
  sensor input can't grow bridges.
- **Noise kills learning substrates.** The fingerprint calibration found that 2 mV of input noise
  stops warm-up entirely. With a level-driven rule, noise barely matters (table above).
- **Closed-loop behavior.** Agents can only change their bridges by generating changing input
  for themselves. That couples behavior to the substrate in a way a real device wouldn't. It may
  explain part of why only closed-loop measures predicted success
  (`experiments/fingerprint/RESULTS.md`).
- **Settings tuned on the old rule** (V_THRESH = 0.01 V, growth_rate = 1e-10, v_max = 0.1 V,
  sensor gain 6) will likely need re-tuning.

All Ag₂S agent results so far (`ag2s_agent`, `ag2s_links`, `ag2s_lowv`, `ag2s_confirm`,
`ag2s_warm`, `fingerprint`) are results *about this model*. They should be re-checked after the
fix before being read as claims about Ag₂S.

## 5. How to fix

**Fix A: minimal, level-driven (recommended first).** Keep everything else and replace the
direction logic:

```python
V_RESET = 0.001   # V, below this the bridge decays (V_reset in Baccetti et al. 2023; tune)
B_DECAY = 10.0    # decay speed-up factor below V_RESET (tune)

v_j  = np.abs(V[iu] - V[ju])
rate = growth_rate * np.exp(np.minimum(BETA * v_j, 20.0)) * dt
dl   = np.where(v_j > V_THRESH,  rate,                # grow while driven
       np.where(v_j < V_RESET,  -B_DECAY * rate,      # decay when undriven
                0.0))                                  # hold in between
```

This is what `demo.py` calls the "level rule". It keeps the exponential voltage sensitivity
(BETA, from the toolkit's Nayak2011) and the threshold, and drops `V_prev` from the growth logic.

**Fix B: ON state depends on the bridge, not the voltage (issue 2).**

```python
G = np.where(L >= L_GAP, G_ON, G_OFF)
```

Optionally add hysteresis: switch ON at `L >= L_GAP`, OFF only once `L < 0.9 * L_GAP`. Better
still, use a smooth tunnelling conductance as a function of gap, as in Baccetti et al. 2023
(Simmons tunnelling), which removes the hard switch altogether.

**Fix C: faithful, polarity-aware (later).** Make the filament state signed and grow it with the
sign of the junction voltage, `dλ/dt = (|V| − V_set)·sgn(V)` above V_set, so reversed bias
dissolves it. That matters once inputs are bipolar or junction orientation is tracked. The
current rectified-input setup can live with Fix A.

**Spontaneous decay.** Fix A's hold band (V_reset < |V| < V_set) gives perfect retention. To get
the forgetting Ohno 2011 describes, add a slow decay in the hold band, e.g.
`dl = -L / tau_decay * dt`, with `tau_decay` setting the memory timescale. That is a knob worth
having for reservoir work.

## 6. Suggested procedure

1. Add the fix to rc_lab behind a switch (`growth_rule="trend" | "level"`, default `"trend"`), so
   past experiments still reproduce and `tests/test_ag2s_nwn.py` keeps passing for `"trend"`.
2. Add tests for `"level"`: steady DC above threshold grows bridges; zero input decays them;
   2 mV jitter barely changes growth versus DC.
3. Re-tune V_THRESH and growth_rate under `"level"` for a sensible fraction of ON junctions
   (check `L` after a run, as the design notes recommend).
4. Re-run the key Ag₂S agent results (warm transfer untrained/learned, test bench) under
   `"level"`, and see which findings survive.
5. Port Fix A/B to the PRC Toolkit, update `prompts/00b_ag2s_nwn.md` (Step 4 and the
   steady-state limitation), and re-run its Ag₂S benchmarks.

## 7. What was implemented: `Ag2SNWNv2` (rc_lab, 2026-11-22)

v1 (`Ag2SNWN`) is unchanged; the last v1-only commit is on branch `archive/ag2s-v1`. v2 lives in
`rc_lab/models/ag2s_nwn_v2.py`, and the triplet selects it with `model_version="v2"`.

| Piece | v2 default | Why |
|---|---|---|
| Growth | grow while \|V\| > v_set = 10 mV (rate as in v1) | Fix A |
| Hold band | 1–10 mV: no change (`tau_decay` optional) | Fix A |
| Undriven | below v_reset = 1 mV, a full bridge dissolves in `t_dissolve` = 120 s | Heuristic: Ag₂S networks hold their state for over a minute after a few seconds of input (Kuncic group 2018, Fig. 3). Replaces the earlier ~1.5 s decay. |
| ON state | ON when the bridge spans the gap, then stays ON until it shrinks below half the gap (`on_hold` = 0.5) | Fix B plus hysteresis. Keeps network conductance ~70,000× above fresh for 60 s after input stops (`experiments/ag2s_v2_sanity/release.py`), qualitatively like the 2018 figure. |

**The alternative, kept available: `on_hold=None`** (exact cutoff at the gap, no hysteresis).
A completed bridge then shorts its own junction, dissolves a sliver and drops OFF, so ON
junctions flicker every step under drive (~10 switches per step in a 20-wire network).
Network conductance also returns to the fresh level within seconds of the input stopping,
even though bridge *length* is remembered for minutes. This is arguably closer to
voltage-collapse-at-contact physics. Whether real Ag₂S networks look like the 2018 figure has not
been checked against hardware. If flicker turns out to matter, either switch to `on_hold=None`
or keep the hysteresis and add bridge noise (`sigma_process`).

Not implemented: polarity (fix C) and gap-dependent tunnelling conductance. Both were judged too
fine-grained to change triplet behavior qualitatively.

## References

- A. Nayak et al., "Rate-limiting processes determining the switching time in a Ag₂S atomic
  switch", *J. Phys. Chem. Lett.* (cited as Nayak2011 in the toolkit): switching time falls
  exponentially with bias.
- T. Ohno, T. Hasegawa et al. (2011), short-term plasticity and long-term potentiation mimicked in
  single inorganic synapses, *Nature Materials* 10: spontaneous decay, STP/LTP.
- V. Baccetti, R. Zhu, Z. Kuncic, F. Caravelli (2023), "Ergodicity, lack thereof, and the
  performance of reservoir computing with memristive networks", arXiv:2310.09530, Appendix A:
  explicit level-driven, polarity-dependent threshold junction model with parameter values.
- Cited there as the model's sources (not read directly here): Hochstetter et al. 2021, *Nature
  Communications* 12; Zhu et al. 2021, *Scientific Reports* 11, 13047; Kuncic et al. 2020, IEEE
  ISCAS; Pershin, Slipko & Di Ventra 2013, *Phys. Rev. E* 87, 022116.
- Theoretical study of gap-type Ag–Ag₂S–Pt atomic switches under DC bias, *Applied Physics A*
  (2019), doi:10.1007/s00339-019-2979-9.
