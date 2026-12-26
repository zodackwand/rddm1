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
- spread of the position within 10% of the true one: 5.4 to 6.6. Unit: samples of the toy signal (length 128), SD of the
  pulse position over the samples of one cue; the true SD is 6. (Tightened on 2026-12-25 from 5 to 7.)
Order: `mf`, then `mfi` (Isthmus), then one spare variant. The first that passes goes to ECG. If none passes, stop and
use flow with 5 steps.

### ECG: MeanFlow against flow at the same sampling budget
- Shift SD 60 ms, 3 training seeds per model, the usual test windows and people.
- Budgets: 10, 50 and 100 network evaluations per window (changed on 2026-12-25 from one budget of 20, before any run).
  The decision is made at 50: MeanFlow 50 samples of 1 step, flow 10 samples of 5 steps. 10 and 100 are reported.
- Measure 1, timing: F1 at 50 ms of the medoid.
- Measure 2, honesty: calibration ratio per person C = sqrt(mean[s² (1 + 1/n)] / mean[(m − t)²]), where over the n samples
  of a beat m and s² are the mean and the unbiased variance of the R time, and t is the true R time. Ideal C = 1,
  C < 1 is overconfident. The error is |log2 C|. The factor (1 + 1/n) makes 4 and 20 samples comparable.
- MeanFlow wins if one measure is better (95% bootstrap CI of the paired difference per person, seeds averaged,
  excludes 0) and the other is not worse by more than 0.05 (F1) or 0.1 (|log2 C|), judged by the CI end.
- The share of true beats found by the samples is reported next to C: C only covers beats within 150 ms.
- The pilot results on these test people (one seed, SD 0 and 60) had been seen when this was written.

## Is a generator needed at all? (added 2026-12-25, before any run of the beat-time network)
Baseline `beat`: a small network predicts the intensity of R-peaks over time (when, how sure, is there a beat at all),
Poisson likelihood; the shape is the mean training beat. Two versions: `beat` with the same protocol as the generators,
`beat_v` with the best checkpoint on validation people. The stronger one per comparison is the one to beat.
- Table: regression, flow 1 / 5 / 25 steps, MeanFlow 1 step, beat, beat_v; SD 0, 30, 60; 3 seeds; one sample and the
  medoid of 10. Wall time (one window, batch of n samples) is reported next to the number of evaluations.
- Measures: F1 at 50 ms of the medoid, |log2 C| as above, and the energy score of 10 samples (time, shape and missing
  beats together; the only one that can reward a correct joint distribution).
- The generator (flow 5 steps, or MeanFlow if it passed) is justified if its energy score with 10 samples is lower than
  that of both beat versions with 10 samples (95% CI of the paired difference per person below 0) on at least one of:
  all windows, irregular rhythm (max RR / min RR > 1.2 around the window), walk + run. Decided at SD 60.
- Expected: with one common shift and a regular rhythm the beat network is as good or better.
- If the generator does not win anywhere, the conclusion is that the beat network is enough for this task.

## Spare MeanFlow variant (added 2026-12-25, after `mf` and `mfi` failed the toy)
`mfp`: MeanFlow with a plain MSE instead of the adaptive weight 1 / (error + c). Same pass rule as above (1 step), last try.
- Known before the run: `mf` 1 step height 0.79, spread 4.2; `mfi` 0.62, 3.1.
- Reason: the weight favours samples with a small error. On a tiny 32-sample version of the toy (MLP, 2 seeds, true spread
  3.0) one step gave spread 2.4 with the weight and 3.2 without it; the height was 0.86 in both.
- Forecast: the spread passes, the height is the risk.

## Personal delay, `align` (added 2026-12-25, before the run and before any result of the table was seen)
- The 16 test people are not used. 3 folds over the training people of PTT-PPG and CapnoBase (seed 7); the median delay and
  the mean beat of every fold come from its own training people. One training seed per fold, fixed last checkpoint.
- Models: regression, flow (5 steps, medoid of 10), beat network (point estimate). Arms: PPG as recorded / aligned.
- Measure: F1 at 50 ms, paired by person, 95% bootstrap CI. r and the energy score are reported.
- Question 1, does a personal delay help a new person: align/calib minus none/none. Yes if the lower end is > 0.
- Question 2, is training on aligned data needed: align/calib minus none/calib (same delay, given only at test).
- Question 3, does a network add anything once the delay is known: model minus template, both align/calib. Yes if the lower
  end is > 0. If no network does, the mean beat at (PPG upstroke - personal delay) is the method to beat from then on.
- Reported only: oracle minus calib (what is left), calib1 (one calibration at rest used for walking and running),
  flow minus beat network.
- `calib` is optimistic for PTT-PPG: the calibration is in the same activity as the test. `calib1` is the realistic one.
- Question 4 (added 2026-12-25 after a look at the pilot, before the run): does a network read the delay of a new person from
  the PPG alone? Seen in the pilot: on the 9 CapnoBase test people the median delay gives F1 0.21 at 50 ms, the networks far more.
  Arm none, nothing given: F1 at 50 ms of the network minus the template at the median delay, paired by person, CapnoBase and
  PTT-PPG apart. Yes for a dataset if the lower end is > 0. The implied delay (true - error) is descriptive only: beats are
  paired within 150 ms, and that alone gives an untrained network an error of 23-34 ms.
- Role of the calibration (stated 2026-12-25, before the run): in our task a new person has only a PPG. `calib`, `calib1` and
  `oracle` use this person's ECG, so they are analysis (how much the delay is worth), never a method. A method may use only
  `none` or `pop`. Question 3 therefore compares a network with an ECG-informed template and sets a ceiling, not a rival.

## Early-stopped flows, `tablev` (added 2026-12-26, before the run, after the `table` results)
- Seen before the run: at SD 0 the flow after 30000 iterations has C 0.45 (3 seeds), the same flow at the validation checkpoint
  (2000 iterations) C 1.50 with a smaller error of the mean beat time (26 against 30 ms), but F1 at 50 ms 0.68 against 0.75.
- Question: is the overconfidence on new people a matter of training length? Scores of `table` for the stored checkpoints
  fm_sd0_s0_v2, fm_sd60_s0_v2, fm_sd0_s0_v2_tr30 (one seed, no training). Yes if at SD 0 the energy score of 10 samples of
  fm_v (5 steps) is below that of fm (95% CI of the paired difference per person below 0). fm_v against beat_v is reported.
- These test people have been used many times: a development result, to be confirmed on fresh people.

## Two steps of MeanFlow on the toy, `toy2` (added 2026-12-26, before the run)
- Status: `mfp` failed the 1-step rule (height 0.83, spread 5.31), so by the rules above MeanFlow does not go to ECG. This is a new
  question, asked because of a number seen after that run and agreed with the user; it is not a rescue of the old rule.
- Seen on seed 0, 2 steps, height / spread: `mfp` 1.05 / 5.92, `mf` 0.91 / 4.67, flow 0.61 / 4.63. Flow with 5 steps 0.95 / 5.40.
- Runs: `mfp`, `mf`, `fm`, seeds 1, 2, 3 (seed 0 does not count), the same net, 20000 iterations, the same evaluation cues and noise.
- Passed if `mfp` with 2 steps has height 0.9 to 1.1 and spread 5.4 to 6.6 on every seed, and the flow with 2 steps on none.
  If the flow passes on any seed there is no gain. Otherwise MeanFlow is closed as a method and the flow with 5 steps stays.
- Second question, does the plain MSE keep the spread better than the adaptive weight: |spread - 6| at 2 steps smaller for `mfp`
  than for `mf` on every seed.
- Reported only: 1 step, and the flow at 5 and 25 steps.
- If passed: MeanFlow with 2 steps on ECG against the flow with 5 steps and `beat_v`; that rule is written before that run.
