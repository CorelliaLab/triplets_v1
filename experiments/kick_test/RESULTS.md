# Kick test — results (2026-11-21, descriptive)

**ESN triplets can't hold experience; Ag₂S triplets with enough loop gain can.** After a
10-second sensory history and then silence, every ESN variant either collapses to one state
or stays busy but forgets its history. Ag₂S triplets with loop gain ≥ 3 settle, within about
15 s, into one of several *lasting* states, and which one depends on what they sensed. Those
states were unchanged from 60 s to 5 min of silence on 3 of 4 wirings.

Figure: `results/kick_test.png`. Scripts: `run.py` (60 s), `verify_ag2s.py` (300 s, 4 wirings,
gains 3/4/6), `plot.py`.

## 60-second run (`run.py`)

| System | After 60 s silence: between / within history | State size | Index |
|---|---|---|---|
| ESN forager (joint radius 1.37) | 3e-15 / 3e-15 | 14 | — (one fixed point) |
| ESN joint radius 2.0 | 10.0 / 10.6 | 13 | 0.94 (busy, forgets) |
| ESN uncoupled, leak × 0.1 | 3e-8 / 2e-10 | 10 | — (converged; ratio is noise) |
| Ag₂S loop gain 0.5 | 0 / 0 | 0 | — (back to rest) |
| Ag₂S loop gain 1 | 0 / 0 | 0 | — (back to rest) |
| Ag₂S loop gain 2 | 6.3 / 5.7 | 12.6 | 1.1 (busy, forgets) |
| Ag₂S loop gain 4 | 5.6 / 0.63 | 12.6 | **8.9** |

All of these matched the written predictions except the last row: I expected Ag₂S at high
gain to settle into one self-sustained pattern regardless of history.

## Verification (`verify_ag2s.py`): 300 s of silence

| Wiring | Gain 3 | Gain 4 | Gain 6 |
|---|---|---|---|
| 3 | 4 end states (index 2.4) | **6 end states (8.9)** | 5 (3.2) |
| 4 | 4 (2.3) | 2 (2.5) | **6 (4.2)** |
| 5 | 5 (3.0) | 5 (3.5) | 5 (**7.4**) |
| 6 | 1 (1.8) | 1 (2.0) | 1 (1.8) |

"End states" = groups of histories whose average final states lie within 2× the
same-history spread of each other (a crude grouping). Between- and within-history distances at
60 s and 300 s agree to within about 5%, so these are lasting states, not slow fades.

## What it might mean (interpretation, not yet checked)

With loop gain ≥ 3, link voltages sit near the 1 V clip, so activity keeps circulating around
the triangle without any input. The sensory history decides which bridges grow far enough to
switch ON during the kick. Circulating voltage then keeps those junctions ON, while unused
bridges dissolve over ~15 s (the knee in the figure). If so, the stored "memory" is a pattern
of conductances held up by a standing pattern of activity: experience imprinted on the
substrate and maintained by the dynamics, with no weights changed by any rule.

## Caveats

- The 1 V clip on links is a modelling choice (amplifier rails). Saturation is probably part
  of what makes several states stable.
- This Ag₂S model is volatile in isolation (bridges dissolve at 0 V); real devices may differ.
- One wiring in four stored nothing. Storage depends on wiring and gain.
- Different lasting states are necessary for learning but not sufficient. Nothing here shows
  that the stored state makes the *next behaviour* better. That needs an Ag₂S agent.

## Mechanism check (`mechanism.py` → `results/waterfall_bridges.png`, `results/heatmap_bridges.png`)

Wiring 3, loop gain 4.

- **Lasting states differ, and they need the loop.** Junction sets differ between histories
  (pairwise overlap 0.31–0.91). Cutting the loop (gain 0) for 20 s dissolves every bridge,
  and restoring the gain afterwards does not bring the state back. The circulating activity is
  what holds the state.
- **The memory is mostly in the flicker, not in which bridges survive.** Most bridges end at
  full length whatever the history (steady: 132 of 167 after `left`, 143 after `right`). What
  differs is which junctions keep **switching every step** through the silence, a sustained
  period-2 ringing: 25 junctions after `left`, 12 after `right`. 38 junctions end in a different
  class (steady / flickering / dissolved) depending on the history.
- **The network is largely saturated.** Storage lives in a minority of junctions; capacity is
  probably limited by that.
- Correction to the interpretation above: "unused bridges dissolve" describes only a few
  junctions (10–12). The ~15 s knee is mostly flicker patterns settling.
