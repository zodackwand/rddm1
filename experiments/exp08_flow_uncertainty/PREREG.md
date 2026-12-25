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

## MeanFlow (added 2026-12-25, before any MeanFlow toy result; the toy results of regression and flow were known)

### Toy: passed if one MeanFlow step gives both
- mean pulse height ≥ 0.9 (ideal 1);
- spread of the position within a cue from 5 to 7 samples (ideal 6).
Checked for `mf` and `mfi` (Isthmus) separately. Only a variant that passes goes to ECG.

### ECG: MeanFlow against flow at the same sampling budget
- Shift SD 60 ms, 3 training seeds per model, the usual test windows and people.
- Budget: 20 network evaluations per window. MeanFlow: 20 samples of 1 step. Flow: 4 samples of 5 steps.
- Measure 1, timing: F1 at 50 ms of the medoid.
- Measure 2, honesty: calibration ratio per person C = sqrt(mean[s² (1 + 1/n)] / mean[(m − t)²]), where over the n samples
  of a beat m and s² are the mean and the unbiased variance of the R time, and t is the true R time. Ideal C = 1,
  C < 1 is overconfident. The error is |log2 C|. The factor (1 + 1/n) makes 4 and 20 samples comparable.
- MeanFlow wins if one measure is better (95% bootstrap CI of the paired difference per person, seeds averaged,
  excludes 0) and the other is not worse by more than 0.05 (F1) or 0.1 (|log2 C|), judged by the CI end.
- The share of true beats found by the samples is reported next to C: C only covers beats within 150 ms.
- The pilot results on these test people (one seed, SD 0 and 60) had been seen when this was written.
