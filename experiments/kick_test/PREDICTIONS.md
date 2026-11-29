# Kick test — can the substrate hold experience after input stops? (descriptive)

Written 2026-11-21, before running.

## Procedure

1. Every run starts from the identical rest state.
2. **Kick:** 10 s of one sensory history into A's two sensors. Histories: `left` (gradient on
   the left), `right`, `both`, and 3 random smooth patterns. Each history is run 4 times with a
   ±2% amplitude jitter, so we know how far apart "the same experience" ends up.
3. **Silence:** 60 s of neutral sensors (0).
4. **Measure, over the silence:** the mean distance between final states of *different*
   histories ("between") and of the *same* history ("within"). State = all reservoir activity
   (ESN), or all bridge lengths plus node voltages (Ag₂S).
   - **Memory index** = between ÷ within at the end of silence.
   - Fading memory: both distances fall toward 0. A rest state that is a fixed point makes
     the index meaningless, so absolute distances are reported too.
   - Chaos without memory: both distances stay large and similar (index ≈ 1).
   - **Storage:** between stays large while within stays small (index ≫ 1, e.g. > 3).

## Systems

- **ESN triplets:** the forager (joint radius 1.37), the same scaled to joint radius 2.0, and
  uncoupled with leak × 0.1.
- **Ag₂S triplets:** three 20-wire networks. A gets 2 sensor electrodes plus 1 from each
  neighbour; B and C get 1 from each neighbour. A link's voltage = loop gain g × a fixed positive
  weighted average of the sender's 5 output electrodes, clipped to [0, 1] V. Sensors: 0.5 V for
  an active side, 0 V when silent. Loop gain g ∈ {0.5, 1, 2, 4}.

## Predictions

- ESN forager: between-history distance collapses within ~5 s; no storage.
- ESN joint radius 2.0: activity keeps going on its own but forgets its history (index ≈ 1).
- ESN slow leak: decays slowly but still converges; no storage by 60 s.
- Ag₂S, g ≤ 1: the loop can't sustain itself, bridges dissolve, everything converges to rest.
- Ag₂S, g ≥ 2: the loop may sustain activity. My guess is that it settles into one
  self-sustained pattern regardless of history (index ≈ 1). Storage here would be the
  surprise worth chasing.
