# Warm-start quick look (2026-11-21, exploratory, 4 trials per wiring)

Question: test trials start the triplet cold (bridges dissolved), while learning happens in one
warm life. Does warming up first change behaviour?

- **Sitting still does not warm it.** 20 s with neutral sensors grew 2% of bridges to full length,
  vs 14% after 20 s of moving through the gradient. Bridges grow from the changing sensory input
  produced by moving, not from elapsed time.
- **Proper warm-up (20 s foraging toward a decoy, then the real food appears, nothing reset),
  learned gains, hits out of 4:** wiring 4: 4 → 0, wiring 5: 0 → 2, wiring 6: 1 → 2,
  wiring 7: 1 → 0; wirings 0–3: 0 → 0. Too few trials to say warm is better or worse overall.
  Warm trials start wherever the decoy run left the agent, so their geometry differs from the
  cold trials.
- **What the paths show (wiring 6, `results/warm_w6.png`):** warmed, the agent skips the opening
  arc and goes straight into the coiling mode, aimed at the food, and crawls onto it (49 s and
  52 s). The coil carries direction information but moves slowly, about 0.06 units/s.
- This supports the user's reading: the coiling "foraging" mode senses direction but is slow.
  Candidate levers: more ground covered per unit time (body speed), or more sensing sensitivity
  (sensor gain).

## Sensitivity salvo (same 4 trials, learned gains from sensor gain 3, only the test-time sensor gain changes)

Hits out of 4 per wiring (cold / warm):

| Wiring | gain 3 | gain 6 | gain 12 |
|---|---|---|---|
| 0 | 0 / 0 | 0 / 2 | 0 / 2 |
| 1 | 0 / 0 | 0 / 0 | 0 / 0 |
| 2 | 0 / 0 | 0 / 0 | 0 / 0 |
| 3 | 0 / 0 | 0 / 0 | 0 / 0 |
| 4 | 4 / 0 | 4 / 2 | 4 / 2 |
| 5 | 0 / 2 | 0 / 2 | 0 / 1 |
| 6 | 1 / 2 | 1 / **4** | 1 / 3 |
| 7 | 1 / 0 | 1 / 0 | 0 / 1 |
| **Total of 32** | 6 / 4 | 6 / **10** | 5 / 9 |

- More sensitivity helps the warm-started agents (4 → 10 of 32 at gain 6) and does nothing for
  cold starts.
- Wiring 6, warm, gain 6 (`results/warm_w6_sg6.png`): 4/4, every path a straight line of small
  coils aimed directly at the food, but slow (42–56 s for 3 units, against a 60 s limit).
  Direction is now right; ground speed is the bottleneck.
- Wiring 4, warm, gain 6: 2/4, faster (27 and 36 s), but two trials circle around or past the food.
- 4 trials per cell: a direction to follow, not a measurement.

## Speed salvo (sensor gain 6; both wheel-speed settings scaled; same 4 trials)

Hits out of 4 per wiring (cold / warm):

| Wiring | speed ×1 | speed ×1.5 | speed ×2 |
|---|---|---|---|
| 0 | 0 / 2 | 1 / 1 | 0 / 1 |
| 1 | 0 / 0 | 0 / 0 | 0 / 0 |
| 2 | 0 / 0 | 0 / 0 | 0 / 0 |
| 3 | 0 / 0 | 0 / 0 | 0 / 1 |
| 4 | 4 / 2 | 4 / 4 | 4 / 4 |
| 5 | 0 / 2 | 0 / 3 | 0 / 3 |
| 6 | 1 / 4 | 3 / 4 | 4 / 4 |
| 7 | 1 / 0 | 0 / 3 | 0 / 3 |
| **Total of 32** | 6 / 10 | 8 / 15 | 8 / **16** |

- Faster wheels bring warm-started agents to 50% (16/32): coin-flip territory across all 8
  wirings, including the weak ones. Wirings 4 and 6 hit 4/4 cold and warm at ×2.
- Wiring 4 warm at ×2 (`results/warm_w4_sg6_speed2.png`): 13–19 s, a looping crawl straight to
  the food. Wiring 6 warm (`warm_w6_sg6_speed2.png`): 28–31 s, coiling directly onto it. Cold
  starts spin in place first (warm-up), then head out.
- Not yet known: how much of this is learning vs. the new sensor/speed settings alone. That
  needs the starting (untrained) gains at the same settings, and 40 trials instead of 4.
- Wirings 1 and 2 never found food in any setting.
