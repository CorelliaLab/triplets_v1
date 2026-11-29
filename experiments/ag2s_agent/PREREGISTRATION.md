# Ag₂S agent — does a substrate that can hold state learn across foods?

Written 2026-11-21, before any Ag₂S agent run.

## Agent

`Ag2STriplet` from the kick test, in the v1 body and world. A gets the two adapted sensors as
voltages `clip(0.5 + k·s, 0, 1)` plus one link from each neighbour. B and C get one link from
each neighbour. Left wheel = `2·(w_L · h_B) − 1`, right wheel = `2·(w_R · h_C) − 1`, with
w fixed, positive and summing to 1. Nothing is trained; no plasticity rule; no taste channel.

## Step 1: capacity search (selection by us, stated openly)

40 configurations drawn at random: wiring seed 0–39, loop gain from {1, 2, 3, 4, 6}, sensor
gain k from {1, 3}. Each scored on 8 single-food trials (food at distance 3, 60 s). The top 3
are re-scored on 40 fresh trials; those reaching food ≥ 50% of the time (random walk: ~5%)
are "foragers". This step only says whether Ag₂S triplets *can* forage. It is not a test of
the claim.

## Step 2: the test (pre-registered)

Each forager: 30 five-food layouts (seeds 100–129), `keep` vs `wipe` (all bridges and voltages
reset after each meal), 300 s cap, the v1 directness metric.

- **H:** directness slope over finds is larger in `keep` than in `wipe`. One-sided Mann–Whitney U
  per forager over runs with ≥ 3 foods eaten, Holm correction across foragers. Needs ≥ 5
  qualifying runs per arm.
- Also reported: mean directness by search number, foods eaten, the kick-test memory index of
  each forager.

## Outcomes

- **No foragers:** Ag₂S triplets as wired here can't forage. Report it; no step 2.
- **H fails:** holding a lasting state is not enough; the stored state doesn't make the next
  search more direct.
- **H holds:** first evidence of experience carried in the dynamics making behaviour better.
  Look at the figures before believing it.

## Change log

(none yet)
