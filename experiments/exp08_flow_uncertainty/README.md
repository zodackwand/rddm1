# Exp 08: regression vs flow matching vs MeanFlow under known timing uncertainty

Data: PTT-PPG + CapnoBase only. In both, PPG and ECG come from one device, so the PPG–ECG delay is physiological.
DaLiA and WESAD are not used (E4 clock, see Exp 07). Windows are 4 s at 128 Hz; the split is by people:
PTT-PPG test = the Exp 06 split, CapnoBase test = 9 of 42 people (seed 31). The first 120 s of every test record are not tested.

Knob: every window's PPG is shifted by δ ~ N(0, SD), SD ∈ {0, 30, 60, 120} ms, clipped at 3 SD.
The model is not told δ. Train and test use the same SD. Test shifts are fixed, and their direction is the same for every SD.

Models: one UNet1D (8.6 M parameters), working in signal space. The PPG is concatenated as an input channel.
Time enters as sinusoids of t and t − r.
- `reg`: MSE.
- `fm`: flow matching, Euler with 1, 2, 5, 10, 25 steps.
- `mf`: MeanFlow, 1 and 2 steps.
- `ae`: the same net and loss as `reg`, but the input is the true ECG. It measures the ceiling of the net and the metrics.

Training: 30k iterations, batch 256, AdamW 2e-4, cosine schedule, EMA 0.999. Time is logit-normal(−0.4, 1); for MeanFlow, r ≠ t in 25% of samples.

Metrics:
- F1 at 50 and 150 ms, HR error, r, RMSE.
- QRS height and width at half height, relative to the true QRS.
- R-time SD over 20 samples on 40 windows per person, compared with √(SD² + own SD at SD 0).
- Path straightness for fm.
- B2, B3, B4 on the same windows and shifts.

```
bash experiments/exp08_flow_uncertainty/run.sh prep    # CPU
bash experiments/exp08_flow_uncertainty/run.sh pilot   # SD 0 and 60, seed 0
bash experiments/exp08_flow_uncertainty/run.sh grid    # SD 0/30/60/120 x seeds 0-2, done runs skipped
bash experiments/exp08_flow_uncertainty/run.sh table      # one table: reg, flow, beat-time network; SD 0/30/60 x 3 seeds
bash experiments/exp08_flow_uncertainty/run.sh table mf   # later: adds MeanFlow (or mfi) once it passed the toy
bash experiments/exp08_flow_uncertainty/run.sh align      # personal delay, cross-validation over training people (align.py)
bash experiments/exp08_flow_uncertainty/run.sh toy mfp    # last MeanFlow variant: plain MSE
bash experiments/exp08_flow_uncertainty/run.sh toy2       # 2 steps, 3 fresh seeds; verdicts: python toy2.py --results results/toy2
bash experiments/exp08_flow_uncertainty/run.sh ae
python experiments/exp08_flow_uncertainty/summarize.py --results <local copy of results/>
```
Stop rule: if at SD 0 flow is far below regression on F1 (summarize prints STOP RULE), look for a bug first.
