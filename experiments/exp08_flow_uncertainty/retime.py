# Exp 08: how much of the models' error is beat timing? On all test windows (no training, GPU):
#   model         the output as is (sample 0; fm 25 steps, mf 1 step)
#   model@trueR   the model's own beat (mean of its output around its detected beats) placed at the true R
#   tpl@model     the population beat (B4 template) placed at the model's detected beats
# Also saves every output (y_<run>.npy) so metrics can be recomputed on the laptop.
#   python retime.py --runs-list reg_sd0_s0 fm_sd0_s0 ...
import argparse
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import EXP, FS, N, TEMPLATE, UNet1D, detect_generated, synth, window_metrics, zs
from prep import window
from train import NETS, NOISE_SEED, generate

STEPS = {"reg": 0, "fm": 25, "mf": 1, "mfi": 1}
H0, H1 = int(round(-TEMPLATE[0] * FS)), int(round(TEMPLATE[1] * FS))


def own_beat(y, det):
    segs = [y[int(round(t * FS)) - H0:int(round(t * FS)) + H1] for t in det
            if int(round(t * FS)) - H0 >= 0 and int(round(t * FS)) + H1 <= N]
    return np.mean(segs, axis=0) if segs else None


def job(args):
    y, truth, ref, tpl = args
    y = y.astype(float)
    det = detect_generated(zs(y)) if y.std() > 0 else np.zeros(0)
    out = {"model": window_metrics(y, truth, ref)[0]}
    beat = own_beat(y, det)
    out["model@trueR"] = window_metrics(synth(ref, beat), truth, ref)[0] if beat is not None else None
    out["tpl@model"] = window_metrics(synth(det[(det >= 0) & (det < N / FS)], tpl), truth, ref)[0] if len(det) else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-list", nargs="+", required=True)
    ap.add_argument("--work", default=str(EXP / "work"))
    ap.add_argument("--runs", default=str(EXP / "runs"))
    ap.add_argument("--out", default=str(EXP / "results/retime"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = pickle.load(open(Path(a.work) / "records.pkl", "rb"))
    records, tpls = data["records"], data["template"]
    test = pd.read_csv(Path(a.work) / "test_windows.csv")
    ex = ProcessPoolExecutor(a.workers)
    rows = []
    for run in a.runs_list:
        model, sd = run.split("_")[0], int(run.split("_sd")[1].split("_")[0])
        net_kind = "small" if "_small" in run else "big"
        net = UNet1D(*NETS[net_kind]).to(dev)
        net.load_state_dict(torch.load(Path(a.runs) / run / "ema.pt", map_location=dev))
        net.eval()
        truth, cond, refs, tpl = [], [], [], []
        for w in test.itertuples():
            e, p, r = window(records[w.rec], w.t0, getattr(w, f"shift_k_{sd}"))
            truth.append(e); cond.append(p); refs.append(r); tpl.append(tpls[w.dataset])
        c = torch.from_numpy(np.array(cond, np.float32))[:, None].to(dev)
        g = torch.Generator(device=dev).manual_seed(NOISE_SEED)
        noise = torch.randn(len(test), 1, N, generator=g, device=dev)
        ys = np.concatenate([generate(model, net, c[i:i + 512], STEPS[model], noise[i:i + 512])[0][:, 0].cpu().numpy()
                             for i in range(0, len(test), 512)])
        np.save(out / f"y_{run}.npy", ys.astype(np.float16))
        for w, res in zip(test.window, ex.map(job, zip(ys, truth, refs, tpl), chunksize=32)):
            for kind, m in res.items():
                if m is not None:
                    rows.append({"run": run, "sd": sd, "kind": kind, "window": int(w), **m})
        print(f"{run}: done", flush=True)
    ex.shutdown()
    pd.DataFrame(rows).to_csv(out / "retime_windows.csv.gz", index=False)


if __name__ == "__main__":
    main()
