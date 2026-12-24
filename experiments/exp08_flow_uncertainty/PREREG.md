# Exp 08: written down before the runs (2026-12-24)

## Condition for the full grid
Regression and flow (one sample, 25 steps) are not worse than B2 on F1 at 50 ms and on r.
- Test: the same windows and people, paired difference per person, 95% bootstrap CI.
- "Not worse" means the mean difference is ≥ 0, or the lower end of the CI is above 0.
- Checked on the v2 runs (validation people, best checkpoint).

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
