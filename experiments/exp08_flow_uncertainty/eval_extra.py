# Exp 08, before the full grid, without training: medoid of 20 samples, sample spread vs the real timing error
# per person (train and test people), B2 on the same windows. Uses the pilot checkpoints runs/*/ema.pt (GPU).
#   python eval_extra.py --sds 0 60
import argparse
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import EXP, FS, N, N_SAMPLES, PAIR_TOL, SHIFT_CLIP, SPREAD_WINDOWS, WIN, UNet1D, detect_generated, synth, window_metrics, zs
from prep import valid_start, window
from train import NOISE_SEED, generate

GEN = {"fm": 25, "mf": 1}   # steps of the generative models
CAP = PAIR_TOL              # s, cap of the distance between beat sets


def beat_set_distance(a, b):
    if len(a) == 0 or len(b) == 0:
        return CAP
    da = np.minimum(np.abs(a[:, None] - b[None]).min(1), CAP).mean()
    db = np.minimum(np.abs(b[:, None] - a[None]).min(1), CAP).mean()
    return 0.5 * (da + db)


def analyse(job):
    """One window: metrics of sample 0, of the medoid, of regression and B2; per true R the sample errors."""
    samples, reg, b2, truth, ref = job
    dets = [detect_generated(zs(y)) if y.std() > 0 else np.zeros(0) for y in samples]
    D = np.array([[beat_set_distance(a, b) for b in dets] for a in dets])
    med = int(np.argmin(D.sum(1)))  # closest to the others by R times; the truth is not used
    out = {}
    for name, y in [("sample", samples[0]), ("medoid", samples[med]), ("reg", reg), ("B2", b2)]:
        out[name], _ = window_metrics(y.astype(float), truth, ref)
    beats = []
    for r in ref:
        errs = [d[np.argmin(np.abs(d - r))] - r for d in dets if len(d) and np.min(np.abs(d - r)) <= PAIR_TOL]
        dm = dets[med]
        em = dm[np.argmin(np.abs(dm - r))] - r if len(dm) and np.min(np.abs(dm - r)) <= PAIR_TOL else np.nan
        if errs:
            e = np.array(errs)
            beats.append({"found": len(e) / len(samples), "spread_ms": 1000 * e.std(), "bias_ms": 1000 * e.mean(),
                          "rms_err_ms": 1000 * np.sqrt(np.mean(e ** 2)), "medoid_err_ms": 1000 * em})
    return out, beats


def windows_for(records, test, part, sd, per_person=SPREAD_WINDOWS):
    """Test: the spread windows of train.py. Train people: evenly spaced valid windows, fixed shifts."""
    rows = []
    if part == "test":
        for _, g in test.groupby("subject"):
            g = g.iloc[np.linspace(0, len(g) - 1, min(per_person, len(g))).astype(int)]
            rows += [(w.rec, w.subject, w.dataset, w.t0, int(getattr(w, f"shift_k_{sd}"))) for w in g.itertuples()]
        return rows
    rng = np.random.default_rng(5)
    by_person = {}
    for i, r in enumerate(records):
        if r["split"] == "train" and r["dataset"] in ("PTT-PPG", "CAPNO"):
            starts = [t for t in np.arange(1.0, r["dur"] - WIN - 1.0, WIN) if valid_start(r, t)]
            by_person.setdefault(r["subject"], []).extend((i, t) for t in starts)
    for s, cand in sorted(by_person.items()):
        pick = [cand[j] for j in np.linspace(0, len(cand) - 1, min(per_person, len(cand))).astype(int)]
        for i, t in pick:
            z = np.clip(rng.standard_normal(), -SHIFT_CLIP, SHIFT_CLIP)
            rows.append((i, s, records[i]["dataset"], t, int(round(z * sd / 1000 * FS))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sds", type=int, nargs="+", default=[0, 60])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--work", default=str(EXP / "work"))
    ap.add_argument("--runs", default=str(EXP / "runs"))
    ap.add_argument("--out", default=str(EXP / "results/extra"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = pickle.load(open(Path(a.work) / "records.pkl", "rb"))
    records, tpl, pop = data["records"], data["template"], data["pop_delay"]
    test = pd.read_csv(Path(a.work) / "test_windows.csv")
    ex = ProcessPoolExecutor(a.workers)

    def load(name):
        m = UNet1D().to(dev)
        m.load_state_dict(torch.load(Path(a.runs) / name / "ema.pt", map_location=dev))
        return m.eval()

    win_rows, beat_rows = [], []
    for sd in a.sds:
        nets = {k: load(f"{k}_sd{sd}_s{a.seed}") for k in ["reg", *GEN]}
        for part in ("test", "train"):
            ws = windows_for(records, test, part, sd)
            truth, cond, refs, b2 = [], [], [], []
            for i, s, ds, t0, k in ws:
                e, p, r = window(records[i], t0, k)
                truth.append(e); cond.append(p); refs.append(r)
                s0 = t0 + k / FS
                up = records[i]["up"]
                beats = up[(up >= s0 - 0.5) & (up < s0 + WIN + 0.5)] - s0 - pop[ds]
                b2.append(synth(beats[(beats >= 0) & (beats < WIN)], tpl[ds]))
            c = torch.from_numpy(np.array(cond, np.float32))[:, None].to(dev)
            reg = np.concatenate([generate("reg", nets["reg"], c[i:i + 512], 0, None)[0][:, 0].cpu().numpy() for i in range(0, len(c), 512)])
            g = torch.Generator(device=dev).manual_seed(NOISE_SEED)
            for model, steps in GEN.items():
                S = np.zeros((len(ws), N_SAMPLES, N), np.float32)
                for k in range(N_SAMPLES):
                    noise = torch.randn(len(ws), 1, N, generator=g, device=dev)
                    for i in range(0, len(ws), 512):
                        y, _ = generate(model, nets[model], c[i:i + 512], steps, noise[i:i + 512])
                        S[i:i + 512, k] = y[:, 0].cpu().numpy()
                jobs = [(S[j], reg[j], b2[j], truth[j], refs[j]) for j in range(len(ws))]
                for j, (m, beats) in enumerate(ex.map(analyse, jobs, chunksize=4)):
                    i, s, ds, t0, k = ws[j]
                    key = {"sd": sd, "part": part, "subject": s, "dataset": ds, "rec": i, "t0": t0, "shift_k": k, "gen": model}
                    for kind, mm in m.items():
                        if kind in ("reg", "B2") and model != "fm":
                            continue  # the same for both generative models: keep once
                        win_rows.append({**key, "kind": kind if kind in ("reg", "B2") else f"{model}_{kind}", **mm})
                    beat_rows += [{**key, **b} for b in beats]
            print(f"sd {sd} {part}: {len(ws)} windows", flush=True)
    ex.shutdown()
    pd.DataFrame(win_rows).to_csv(out / "windows.csv.gz", index=False)
    pd.DataFrame(beat_rows).to_csv(out / "beats.csv.gz", index=False)


if __name__ == "__main__":
    main()
