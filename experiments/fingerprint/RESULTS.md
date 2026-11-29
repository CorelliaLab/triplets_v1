# Fingerprinting reservoirs — first pass (2026-11-22, exploratory + one pre-registered check)

Goal: compare Ag₂S triplet wirings by their behavior, measured from outside, and find *why*
some wirings make good chemotaxis agents and others don't. Method notes live in the project doc
`behavioral-fingerprinting-notes.md`; code is in this folder (`fp.py` and scripts below).

Setting throughout: untrained link gains 4 (and learned gains where noted), soft link cap 0.1 V,
sensor gain 6, wheel speed ×2. These are the confirmatory-run settings.

## Headline

1. **Calibration matters, and it taught us something about the model.** In this Ag₂S model a
   bridge grows only while its junction voltage is *rising* (the direction comes from the sign
   of dV). Even 2 mV of per-step input noise randomizes that sign, so the network never warms.
   The open-loop baseline therefore has to be smooth, the way the body's motion makes it, and
   noise is put on the readout instead (a 1 mV voltmeter). Closed-loop sensors sit at their clip
   limits ~86–90% of the time, so the real input is close to a switching signal.
2. **One baseline describes the input, not the reservoir.** Skins (response-equivalence
   geometry) built on one input stream identify the right wiring on a second stream only 1/16
   times. Averaging scalar features over 8 independent baselines brings split-half reliability
   to 0.6–0.9 and identification to 6/16 (untrained) and 8/16 (learned); chance is 1.
3. **Reliable substrate features still don't predict the task.** Untrained food success is
   itself very reliable (test-retest r = 0.94, 80 trials per wiring). Yet sensitivity (FIM), memory
   (forgetting), and left-right resolution show |ρ| ≤ 0.29 with success, n = 16. The best is
   warm-up (bridges at full length), ρ = +0.48, p = 0.06.
4. **A closed-loop test bench does.** Same body, an endless linear gradient (the same local
   gradient as the food world), no food, no walls. Drift efficiency (net uphill progress per
   distance travelled) predicts food success: ρ = +0.73, p = 0.001, n = 16. Heading (the angle
   of net travel from straight uphill) does as well: ρ = −0.73. Good wirings climb within
   ~10–40° of uphill. Poor ones travel across the gradient at 60–85°, and w4 and w12 go downhill.
5. **Pre-registered check on fresh wirings 16–31** (`PREDICTIONS.md`), all one-sided:
   - P1, bench drift → success: ρ = +0.70, p = 0.001. **Pass.**
   - P2, warm-up → bench drift: ρ = +0.46, p = 0.035. **Pass.**
   - P3, left/right kick separation → bench drift: ρ = +0.43, p = 0.047. **Pass (barely).**
   - P4, both → success: warm-up ρ = +0.46, p = 0.038 (pass); left/right separation ρ = +0.07,
     p = 0.40 (fail).
6. **Learning (wirings 8–15).** Real-reward learning moved wirings 9 and 15 up the test bench
   (drift efficiency +0.10 and +0.23), matching their large learning benefit. Across all 8 the
   relation is weak (ρ = +0.29, n = 8). Learning left no clear trace in the substrate features
   (all |ρ| ≤ 0.29).

## Reading

- The difference between wirings **lives mostly in the closed loop** (reservoir × body × world),
  not in what the substrate does to an input we choose. Of the substrate properties, two carry
  over: **how much it warms up** (bridge growth under realistic input) and **how strongly a
  short left/right difference separates its outputs**. They predict closed-loop drift moderately,
  ρ ≈ 0.45, on fresh wirings.
- Two closed-loop numbers capture task-relevant quality without using the task: **drift
  efficiency** and **heading angle**. Heading is new. Most poor wirings *do* respond to the
  gradient, but they travel at the wrong angle to it.
- A tested and *rejected* idea: a "frozen straight-line trap", where constant input means no
  bridge change, which means constant motors. Dead wirings don't spend more time in that state
  during food trials (ρ = −0.02).

## Limitations

- Warm-up is still in progress during the measurement window on many baselines: bridges keep
  growing after the 20 s mark. Fingerprints mix warm-up with the warm state.
- With 16 + 16 wirings, only strong patterns show. P3 passed at p = 0.047.
- The test bench is task-*adjacent*: a gradient is still a taxis setting. For manipulation it
  needs its own bench (a standard plant plus a standard field).
- FIM is computed from finite perturbations (2.5 units, 1-s windows), because the clipped,
  switching response makes pointwise derivatives step-size dependent.
- The skin as built is dominated by the shared input and by outliers; it isn't used for any
  conclusion here.

## Files

| Script | What it does |
|---|---|
| `fp.py` | library: baseline, attributes, warm state, FIM, forgetting, resolution, skin, diffusion map |
| `run.py` | single-baseline fingerprints, all pieces incl. skin (`results/fp_w*_*.pkl`) |
| `multi_base.py` | 8-baseline fingerprints (`results/mb_w*_*.pkl`) |
| `mb_analyse.py` | reliability, identification, validity tables (`results/mb_features_*.json`) |
| `closed_loop.py` | recorded food trials for mechanism checks (`results/cl_w*.pkl`) |
| `dyno.py` | closed-loop test bench in a linear gradient (`results/dyno_w*_*.pkl`) |
| `outcomes_w0_7.py`, `outcome_retest.py` | untrained success at confirmatory settings, and retest |
| `confirm.py`, `PREDICTIONS.md` | pre-registered check on wirings 16–31 (`results/confirm_w*.json`) |
| `figs.py` | figures in `results/figs/` |
