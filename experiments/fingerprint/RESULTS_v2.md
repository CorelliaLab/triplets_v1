# Test bench re-run on the v2 Ag2S model (2026-11-22)

Protocol and predictions: `PREDICTIONS_v2.md`. Script: `v2_rerun.py`; chance control:
`blind_control.py`. Data: `results/v2/`.

## Result: the v1 findings do not carry over at these settings

| | v1 (wirings 0–31) | v2 (wirings 0–31) |
|---|---|---|
| Mean untrained food success | 0.33 | 0.16 |
| Mean test-bench drift efficiency | 0.106 | 0.009 |

Pre-registered predictions (one-sided, n = 32):
- Q1, drift efficiency → success: ρ = +0.25, p = 0.087. **Fail.**
- Q2, |heading| → success: ρ = −0.17, p = 0.18. **Fail.**
- Q3, warm-up → drift: ρ = −0.33, wrong direction. **Fail.**
- Q4, left/right separation → drift: ρ = −0.02. **Fail.**

Wiring rankings carry over only partly: v1 vs v2 success ρ = +0.37 (p = 0.04).

**Chance control.** The same v2 agents with blinded sensors find food 0.091 of the time.
Seeing agents (0.158) beat that on 23 of 32 wirings (Wilcoxon p = 0.005), so there is some
taxis. But seeing and blind success rank the wirings similarly (ρ = 0.61): under v2, success
is mostly set by how the agent searches, not by how it follows the gradient.

## Reading

- Under v2 with these settings, untrained agents barely climb the gradient (mean drift ≈ 0).
  A test bench that measures climbing has little to measure, so it can't rank them. The
  Q1/Q2 failures are mainly a loss of range, not evidence that the bench is invalid.
- The agent settings (soft cap 0.1 V, sensor gain 6, wheel speed ×2) were found by sweeping for
  performance *on v1*, which favors v1. v2 was matched to v1's bridge operating point only.
- Q3 reversing suggests the v1 link between warm-up and climbing was tied to v1's quirk, where
  bridges grew only on rising voltage, which moving agents generate for themselves. Treat the
  v1 substrate→bench links as v1-specific until shown otherwise.

## Next

Re-tune the agent settings for v2 using the test bench itself as the target (drift efficiency
in a gradient, no food), which avoids tuning on food success. Then re-test Q1–Q4 on fresh
wirings.
