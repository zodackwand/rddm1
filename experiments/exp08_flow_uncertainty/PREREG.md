# Exp 08: written down before the runs (2026-12-24)

## Condition for the full grid (revised 2026-12-25, before the v2 results were opened)
Non-inferiority to B2 with margin δ = 0.05, on both F1 at 50 ms and r, at SD 0 and at SD 60.
- Test: paired difference model − B2 per test person, 95% bootstrap CI over people. Passed if the lower end of the CI is > −0.05.
- Models: regression and flow (one sample, 25 steps).
- Configuration (net size, BIDMC or not) is chosen on the validation people (lowest validation loss), never on the test people.
- Superiority (lower end of the CI > 0) is reported separately; it is not part of the condition.
- Why revised: the first wording ("mean ≥ 0 or lower end > 0") reduces to the sign of the mean (found by the unit tests).
  The pilot numbers were already seen when this was written; the v2 numbers were not.

## Forecast: F1 at 50 ms as a share of F1 at SD 0
| | SD 30 | SD 120 |
|---|---|---|
| regression | 0.90 | 0.32 |
| flow, one sample | 0.76 | 0.23 |

## Fixed before the runs
- Validation people (seed 7): 3 of PTT-PPG and 6 of CapnoBase training people.
- Records with < 30% of R matched to a PPG upstroke are not trained on. This was written down after 0149 (0.00) came up in prep.
- Isthmus: 5% of pairs with r = 0, t ~ U(0, 1). This is the data edge in our convention (t = 1 is noise), mapped from the paper's convention (t = 1 is data).
- Medoid: the sample closest to the others by its R times. The truth is not used.
- The toy counts as passed if MeanFlow at 1 step gives pulse height ≈ 1 (≥ 0.9). Only then do we go back to ECG.
