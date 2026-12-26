# Exp 08, one table: regression, flow (1 / 5 / 25 steps), MeanFlow (1 step) and a beat-time network, 3 seeds.
#   python table.py eval --run fm_sd60_s0            GPU: samples, medoids, equal budgets, calibration, wall time
#   python table.py summary --results <results dir>  laptop: tables
# beat: a small network gives the intensity of R-peaks over time (when, how sure, is there a beat at all); the shape is
# the mean training beat (B4 template). It answers "why generate ECGs at all?".
import argparse
import glob
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from common import EXP, FS, N, PAIR_TOL, WIN, detect_generated, synth, window_metrics, zs

BUDGETS = [10, 50, 100]                      # network evaluations per window
N_MEDOID = 10
STEPS = {"reg": [0], "beat": [0], "fm": [1, 5, 25], "mf": [1], "mfi": [1], "mfp": [1]}
MIN_RR, SMOOTH = 0.3, 0.03                   # s: beats closer than MIN_RR are one; smoothing only to find the peaks
IRREGULAR = 1.2                              # max RR / min RR around the window above this: irregular rhythm
N_BOOT = 2000


def run_label(run):
    """beat_sd0_s0_v2_small -> beat_v; fm_sd0_s0_v2 -> fm_v; fm_sd0_s0_v2_tr30 -> fm_v_tr30."""
    model, _, rest = run.partition("_v2")
    model = model.split("_")[0]
    if not _:
        return model
    return f"{model}_v" + (rest.replace("_small", "") if model == "beat" else rest)


def sizes(steps):
    """Numbers of samples to score for a generator with this many steps."""
    return sorted({1, N_MEDOID} | {b // steps for b in BUDGETS if b >= steps})


# ---------------------------------------------------------------- the beat-time network: intensity -> beats
def blobs(lam):
    """Splits the intensity into one piece per beat: [(first, last + 1, mass)]; the cuts are the minima between peaks."""
    sm = gaussian_filter1d(lam, SMOOTH * FS, mode="constant")
    pk = find_peaks(np.pad(sm, 1), distance=int(MIN_RR * FS))[0] - 1
    if len(pk) == 0:
        return []
    cuts = [0] + [a + int(np.argmin(sm[a:b + 1])) for a, b in zip(pk[:-1], pk[1:])] + [len(lam)]
    return [(lo, hi, float(lam[lo:hi].sum())) for lo, hi in zip(cuts[:-1], cuts[1:])]


def beat_point(lam):
    """Beats at the median time of every piece that holds at least half a beat."""
    return np.array([(lo + np.searchsorted(np.cumsum(lam[lo:hi]), m / 2)) / FS for lo, hi, m in blobs(lam) if m >= 0.5])


def beat_samples(lam, n, rng):
    """n sets of beats: a beat is there with probability min(mass, 1), its time is drawn from its piece."""
    out = [[] for _ in range(n)]
    for lo, hi, m in blobs(lam):
        if m <= 0:
            continue
        t = rng.choice(np.arange(lo, hi), size=n, p=lam[lo:hi] / m) / FS
        for k in np.flatnonzero(rng.random(n) < m):
            out[k].append(t[k])
    return [np.array(sorted(o)) for o in out]


# ---------------------------------------------------------------- scores of a set of samples
def set_distances(dets):
    """Distance between beat sets by time (as eval_extra.beat_set_distance), all pairs."""
    from eval_extra import beat_set_distance
    D = np.zeros((len(dets), len(dets)))
    for i in range(len(dets)):
        for j in range(i):
            D[i, j] = D[j, i] = beat_set_distance(dets[i], dets[j])
    return D


def energy_score(S, truth):
    """Mean distance to the truth minus half the mean distance between samples, in RMSE units; lower is better.
    Proper for time, shape and missing beats together. One sample (or regression): the RMSE."""
    n = len(S)
    a = np.sqrt(((S - truth) ** 2).mean(1)).mean()
    if n < 2:
        return float(a)
    G = S @ S.T / S.shape[1]
    d = np.sqrt(np.maximum(np.diag(G)[:, None] + np.diag(G)[None] - 2 * G, 0))
    np.fill_diagonal(d, 0)
    return float(a - 0.5 * d.sum() / (n * (n - 1)))


def calibration_sums(dets, ref):
    """PREREG.md: sums for C = sqrt(mean[s2 (1 + 1/n)] / mean[(m - t)2]) over the true beats, and the share found."""
    num = den = beats = found = 0.0
    for t in ref:
        x = np.array([d[np.argmin(np.abs(d - t))] for d in dets if len(d) and np.min(np.abs(d - t)) <= PAIR_TOL])
        found += len(x) / len(dets)
        if len(x) >= 2:
            num += x.var(ddof=1) * (1 + 1 / len(x)); den += (x.mean() - t) ** 2; beats += 1
    return {"cal_num": num, "cal_den": den, "cal_beats": beats, "found": found / len(ref)}


def score(job):
    """One window: medoid, energy score and calibration of the first n samples, for every n."""
    S, truth, ref, ns = job
    S = S.astype(float)
    dets = [detect_generated(zs(y)) if y.std() > 0 else np.zeros(0) for y in S]
    D, rows = set_distances(dets), []
    for n in ns:
        med = int(np.argmin(D[:n, :n].sum(1)))
        m, err = window_metrics(S[med], truth, ref)
        rows.append({"n": n, **m, "abs_err_ms": float(np.mean(np.abs(err))) if err else np.nan,
                     "err_ms": float(np.median(err)) if err else np.nan, "es": energy_score(S[:n], truth),
                     **(calibration_sums(dets[:n], ref) if n > 1 else {})})
    return rows


def beat_job(job):
    lam, truth, ref, tpl, seed = job
    lam = lam.astype(float)
    m, err = window_metrics(synth(beat_point(lam), tpl), truth, ref)
    m["abs_err_ms"] = float(np.mean(np.abs(err))) if err else np.nan
    m["err_ms"] = float(np.median(err)) if err else np.nan
    n = max(BUDGETS)
    S = np.array([synth(b, tpl) for b in beat_samples(lam, n, np.random.default_rng(seed))])
    rows = score((S, truth, ref, sorted({N_MEDOID, *BUDGETS})))
    return [{"n": 1, **m, "es": m["rmse"]}] + rows


# ---------------------------------------------------------------- eval (GPU)
def evaluate(a):
    import torch
    from common import UNet1D
    from prep import window
    from train import NETS, NOISE_SEED, generate, log_intensity
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = pickle.load(open(Path(a.work) / "records.pkl", "rb"))
    records, tpls = data["records"], data["template"]
    test = pd.read_csv(Path(a.work) / "test_windows.csv")
    if a.limit:
        test = test.iloc[np.linspace(0, len(test) - 1, a.limit).astype(int)]
    model, sd, seed = a.run.split("_")[0], int(a.run.split("_sd")[1].split("_")[0]), int(a.run.split("_s")[2].split("_")[0])
    net = UNet1D(*NETS["small" if model == "beat" or "_small" in a.run else "big"]).to(dev)
    net.load_state_dict(torch.load(Path(a.runs) / a.run / "ema.pt", map_location=dev))
    net.eval()
    truth, cond, refs, tpl, ratio = [], [], [], [], []
    for w in test.itertuples():
        rec = records[w.rec]
        e, p, r = window(rec, w.t0, getattr(w, f"shift_k_{sd}"))
        rr = np.diff(rec["r"][(rec["r"] >= w.t0 - 1) & (rec["r"] < w.t0 + WIN + 1)])
        truth.append(e); cond.append(p); refs.append(r); tpl.append(tpls[w.dataset]); ratio.append(rr.max() / rr.min())
    c = torch.from_numpy(np.array(cond, np.float32))[:, None].to(dev)
    label = run_label(a.run)
    rows = []

    def add(steps, results):
        for w, q, res in zip(test.window, ratio, results):
            for r in res:
                nfe = 1 if model in ("beat", "reg") else steps * r["n"]
                rows.append({"model": label, "steps": steps, "sd": sd, "seed": seed, "window": int(w), "rr_ratio": q, "nfe": nfe, **r})

    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()

    def clock(f, reps=30):
        ts = []
        for i in range(reps + 5):
            sync(); t0 = time.perf_counter(); f(); sync()
            ts.append(time.perf_counter() - t0)
        return 1000 * float(np.median(ts[5:]))

    speed, noise_g = [], torch.Generator(device=dev).manual_seed(NOISE_SEED)
    reps = 3 if a.limit else 30
    with torch.no_grad(), ProcessPoolExecutor(a.workers) as ex:
        for steps in STEPS[model]:
            if model == "beat":
                lam = np.concatenate([log_intensity(net, c[i:i + 512]).exp()[:, 0].cpu().numpy() for i in range(0, len(c), 512)])
                np.save(out / f"lam_{a.run}.npy", lam.astype(np.float32))
                jobs = [(lam[j], truth[j], refs[j], tpl[j], j) for j in range(len(lam))]
                add(steps, ex.map(beat_job, jobs, chunksize=8))
                t0 = time.perf_counter()
                for j in range(min(20, len(lam))):
                    synth(beat_point(lam[j].astype(float)), tpl[j])
                post = 1000 * (time.perf_counter() - t0) / min(20, len(lam))
                speed.append({"steps": 0, "n": 1, "gpu_ms": clock(lambda: log_intensity(net, c[:1]), reps), "cpu_ms": post})
                continue
            ns = [1] if model == "reg" else sizes(steps)
            S = np.zeros((len(test), max(ns), N), np.float32)
            for k in range(max(ns)):  # samples of a smaller n are the first ones of a larger n
                noise = torch.randn(len(test), 1, N, generator=noise_g, device=dev)
                for i in range(0, len(test), 512):
                    S[i:i + 512, k] = generate(model, net, c[i:i + 512], steps, noise[i:i + 512])[0][:, 0].cpu().numpy()
            add(steps, ex.map(score, ((S[j], truth[j], refs[j], ns) for j in range(len(test))), chunksize=8))
            for n in ns:  # one window: its n samples go through the network as one batch
                cn, zn = c[:1].expand(n, -1, -1), torch.randn(n, 1, N, device=dev)
                t0, reps_cpu = time.perf_counter(), 5
                for j in range(reps_cpu):
                    if n > 1:
                        d = [detect_generated(zs(y.astype(float))) for y in S[j, :n]]
                        np.argmin(set_distances(d).sum(1))
                cpu = 1000 * (time.perf_counter() - t0) / reps_cpu if n > 1 else 0.0
                speed.append({"steps": steps, "n": n, "gpu_ms": clock(lambda: generate(model, net, cn, steps, zn), reps), "cpu_ms": cpu})
            print(f"{a.run} steps {steps}: done", flush=True)
    pd.DataFrame(rows).to_csv(out / f"windows_{a.run}.csv.gz", index=False)
    name = torch.cuda.get_device_name() if dev == "cuda" else "cpu"
    pd.DataFrame(speed).assign(model=label, sd=sd, seed=seed, device=name).to_csv(out / f"speed_{a.run}.csv", index=False)


# ---------------------------------------------------------------- summary (laptop)
def per_person(d, cols, keys):
    """Mean over windows, then over seeds; honesty |log2 C| is computed per person and seed from the sums."""
    g = d.groupby(keys + ["seed", "subject"])
    m = g[cols].mean()
    s = g[["cal_num", "cal_den"]].sum(min_count=1)
    m["C"] = np.sqrt(s.cal_num / s.cal_den.where(s.cal_den > 0))
    m["abs_log2C"] = np.log2(m.C.where(m.C > 0)).abs()
    return m.groupby(keys + ["subject"]).mean()


def paired(per, a, b, cols):
    rng, rows = np.random.default_rng(31), []
    for c in cols:
        x = (per.loc[a][c] - per.loc[b][c]).dropna().to_numpy()
        if len(x) < 2:
            continue
        bs = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
        rows.append({"metric": c, "diff": x.mean(), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
    return rows


def summary(a):
    res = Path(a.results)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    test = pd.read_csv(res / "test_windows.csv")[["window", "subject", "dataset", "activity"]]
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(res / "table/windows_*.csv.gz")))], ignore_index=True)
    base = pd.read_csv(res / "baselines/windows.csv.gz")
    base = base[base.sd.isin(d.sd.unique()) & base.window.isin(d.window)].assign(n=1, nfe=0, es=lambda x: x.rmse)
    base["rr_ratio"] = base.window.map(d.drop_duplicates("window").set_index("window").rr_ratio)
    d = pd.concat([d, base], ignore_index=True).merge(test, on="window")
    d["label"] = d.model + np.where(d.steps > 0, "_" + d.steps.astype(str), "")
    cols = ["f1_50ms", "f1_150ms", "hr_err", "pearson", "rmse", "qrs_amp_ratio", "es", "found"]
    seeds = d.groupby(["sd", "label"]).seed.nunique()
    speed = pd.concat([pd.read_csv(f) for f in glob.glob(str(res / "table/speed_*.csv"))])
    speed["label"] = speed.model + np.where(speed.steps > 0, "_" + speed.steps.astype(str), "")
    speed = speed.groupby(["label", "n"])[["gpu_ms", "cpu_ms"]].median()

    per = per_person(d, cols, ["sd", "label", "n"])
    tab = per.groupby(["sd", "label", "n"]).mean()
    tab["nfe"] = d.groupby(["sd", "label", "n"]).nfe.first()
    tab = tab.reset_index().join(speed, on=["label", "n"])
    tab["seeds"] = [seeds[(r.sd, r.label)] for r in tab.itertuples()]
    tab.to_csv(res / "table/summary.csv", index=False)
    show = ["label", "n", "nfe", "seeds"] + cols + ["C", "abs_log2C", "gpu_ms", "cpu_ms"]
    print("n = samples per window (medoid if > 1; for beat n = 1 is its point estimate). es: lower is better. C: ideal 1.")
    for sd, g in tab.groupby("sd"):
        print(f"\n== MAIN TABLE, shift SD {sd} ms")
        print(g[g.n.isin([1, N_MEDOID])][show].round(3).to_string(index=False))
        print(f"\n== equal number of network evaluations, shift SD {sd} ms")
        q = g[g.nfe.isin(BUDGETS)].sort_values(["nfe", "label"])
        print(q[["nfe", "label", "n", "f1_50ms", "es", "C", "abs_log2C", "found", "gpu_ms", "cpu_ms"]].round(3).to_string(index=False))

    out = []
    have = set(tab.label)
    for part, sel in {"all": d.window > -1, "irregular rhythm": d.rr_ratio > IRREGULAR, "walk + run": d.activity.isin(["walk", "run"])}.items():
        p = per_person(d[sel], cols, ["sd", "label", "n"])
        for sd in sorted(d.sd.unique()):
            pairs = [((sd, g, N_MEDOID), (sd, b, N_MEDOID)) for g in ("fm_5", "mf_1", "mfi_1", "mfp_1") for b in ("beat", "beat_v")]
            pairs += [((sd, "fm_v_5", N_MEDOID), (sd, b, N_MEDOID)) for b in ("fm_5", "beat_v")]
            pairs += [((sd, m, b), (sd, "fm_5", b // 5)) for m in ("mf_1", "mfi_1", "mfp_1") for b in BUDGETS]
            for x, y in pairs:
                if x in p.index.droplevel("subject") and y in p.index.droplevel("subject"):
                    out += [{"windows": part, "sd": sd, "a": f"{x[1]} n={x[2]}", "minus": f"{y[1]} n={y[2]}", **r}
                            for r in paired(p, x, y, ["f1_50ms", "es", "hr_err", "abs_log2C"])]
    out = pd.DataFrame(out)
    out.to_csv(res / "table/paired.csv", index=False)
    print("\n== paired by person, 95% CI (f1: higher is better; es, hr_err, abs_log2C: lower is better)")
    print(out.round(3).to_string(index=False))
    print("\nlabels:", sorted(have))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--run", required=True)
    e.add_argument("--work", default=str(EXP / "work"))
    e.add_argument("--runs", default=str(EXP / "runs"))
    e.add_argument("--out", default=str(EXP / "results/table"))
    e.add_argument("--limit", type=int, default=0, help="only this many windows (code test)")
    e.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    s = sub.add_parser("summary")
    s.add_argument("--results", required=True)
    a = ap.parse_args()
    evaluate(a) if a.cmd == "eval" else summary(a)


if __name__ == "__main__":
    main()
