# Exp 08 align: what does knowing a new person's PPG delay give? The test people are NOT used: 3 folds over the training
# people of PTT-PPG and CapnoBase, every one of them is a "new person" in one fold. One job trains and scores one model.
#   python align.py run --model fm --arm align --fold 0     GPU
#   python align.py summary --results <results dir>         laptop
# Arm `none`: PPG as recorded. Arm `align`: every training record's PPG is moved by its own delay (from its ECG), so its
# upstrokes stand on the R-peaks. Delay given for a new person:
#   none    nothing (arm none only)
#   pop     median delay of the training people of the dataset
#   calib   from the first 120 s of the same record, which are never scored: a calibration with an ECG
#   calib1  one calibration per person: the first 120 s of the sitting record, used for walking and running too
#   oracle  from the ECG of the window itself: an upper bound, not a method
# In the arm none the input is moved by (delay - pop), so the network sees a person with the usual delay.
import argparse
import glob
import json
import math
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import EXP, FS, N, WIN, UNet1D, synth, window_metrics
from prep import CALIB, MARGIN, delays, template, valid_start, window
from table import N_MEDOID, beat_job, paired, per_person, score
from train import BATCH, EMA, LR, MIN_MATCHED, NETS, NOISE_SEED, WARMUP, Sampler, generate, log_intensity, loss_fn

DATASETS = ("PTT-PPG", "CAPNO")
FOLDS, FOLD_SEED = 3, 7
STEPS = {"reg": 0, "fm": 5, "beat": 0}      # flow: the fewest steps that passed the toy
CONDS = {"none": ["none", "calib", "calib1", "oracle"], "align": ["pop", "calib", "calib1", "oracle"]}


def split_folds(records):
    """{subject: fold} over the training people, balanced within a dataset."""
    rng, fold = np.random.default_rng(FOLD_SEED), {}
    for ds in DATASETS:
        people = sorted({r["subject"] for r in records if r["split"] == "train" and r["dataset"] == ds})
        for i, p in enumerate(rng.permutation(people)):
            fold[str(p)] = i % FOLDS
    return fold


def shifted(rec, k):
    """The record with its PPG read k samples later (upstrokes move with it). |k| / FS must stay within MARGIN."""
    assert 0 <= k <= MARGIN * FS
    return {**rec, "ppg": rec["ppg"][k:], "up": rec["up"] - k / FS}


def to_k(d):
    return int(round(float(np.clip(d, 0, MARGIN)) * FS))


def delay_for(rec, how, pop, rest, t0):
    """Delay in seconds that the condition assumes for a window of a new person."""
    p = pop[rec["dataset"]]
    if how in ("none", "pop"):
        d = p
    elif how == "calib":
        d = rec["delay_calib"]
    elif how == "calib1":
        d = rest.get(rec["subject"], np.nan)
    else:
        dw, share = delays(rec["r"][(rec["r"] >= t0) & (rec["r"] < t0 + WIN)], rec["up"])
        d = dw if share >= 0.5 else rec["delay"]
    return d if np.isfinite(d) else p


def rest_delays(records):
    """Calibration delay of the resting record of every person (PTT-PPG: sit; CapnoBase: the only one)."""
    return {r["subject"]: r["delay_calib"] for r in records if "_" not in r["record"] or r["record"].endswith("_sit")}


def new_windows(recs):
    """Non-overlapping valid windows after the calibration part, as prep.py does for the test people."""
    rows = []
    for i, rec in enumerate(recs):
        for t0 in np.arange(CALIB, rec["dur"] - WIN - MARGIN, WIN):
            if valid_start(rec, t0):
                rows.append({"rec": i, "record": rec["record"], "subject": rec["subject"], "dataset": rec["dataset"],
                             "activity": rec["record"].split("_")[1] if "_" in rec["record"] else "rest", "t0": float(t0)})
    return pd.DataFrame(rows)


def point_job(args):
    y, truth, ref = args
    m, err = window_metrics(y, truth, ref)
    return {"n": 1, **m, "abs_err_ms": float(np.mean(np.abs(err))) if err else np.nan,
            "err_ms": float(np.median(err)) if err else np.nan, "es": m["rmse"]}


def fit(model, recs, iters, dev, name):
    torch.manual_seed(0)
    ch, emb = NETS["small" if model == "beat" else "big"]
    net, ema = UNet1D(ch, emb).to(dev), UNet1D(ch, emb).to(dev)
    ema.load_state_dict(net.state_dict()); ema.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / WARMUP) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / iters))))
    sampler, log, t0 = Sampler(recs, 0, np.random.default_rng(1000)), [], time.time()
    for it in range(iters):
        x, c = sampler.batch(BATCH, r_map=model == "beat")
        loss, raw = loss_fn(model, net, x.to(dev), c.to(dev))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1 - EMA)
        if it % 500 == 0 or it == iters - 1:
            log.append({"iter": it, "loss": float(raw), "s": time.time() - t0})
            print(f"{name} it {it} loss {float(raw):.4f} {time.time() - t0:.0f}s", flush=True)
    return ema.eval(), log


def run(a):
    name = f"{a.model}_{a.arm}_f{a.fold}"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out / f"meta_{name}.json").exists():
        print(f"{name}: done already, skipped")
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    records = pickle.load(open(Path(a.work) / "records.pkl", "rb"))["records"]
    records = [r for r in records if r["split"] == "train" and r["dataset"] in DATASETS]  # test people are dropped here
    fold = split_folds(records)
    new = [r for r in records if fold[r["subject"]] == a.fold]
    old = [r for r in records if fold[r["subject"]] != a.fold and r["matched_share"] >= MIN_MATCHED and np.isfinite(r["delay"])]
    assert not {r["subject"] for r in new} & {r["subject"] for r in old}
    present = sorted({r["dataset"] for r in old})
    pop = {ds: float(np.median([r["delay"] for r in old if r["dataset"] == ds and r["matched_share"] >= 0.8])) for ds in present}
    tpl, rest = {ds: template(old, ds) for ds in present}, rest_delays(new)
    print(f"{name}: {len({r['subject'] for r in old})} training people, {len({r['subject'] for r in new})} new people, pop delay {pop}", flush=True)
    t0 = time.time()
    ema, log = fit(a.model, [shifted(r, to_k(r["delay"])) for r in old] if a.arm == "align" else old, a.iters, dev, name)
    train_s = time.time() - t0
    Path(a.runs).mkdir(parents=True, exist_ok=True)
    torch.save(ema.state_dict(), Path(a.runs) / f"align_{name}.pt")

    win = new_windows(new)
    if a.limit:
        win = win.iloc[np.linspace(0, len(win) - 1, a.limit).astype(int)].reset_index(drop=True)
    steps, ns = STEPS[a.model], [1, N_MEDOID] if a.model == "fm" else [1]
    g = torch.Generator(device=dev).manual_seed(NOISE_SEED)
    noise = torch.randn(len(win), max(ns), 1, N, generator=g, device=dev)  # the same noise for every condition
    rows = []
    with torch.no_grad(), ProcessPoolExecutor(a.workers) as ex:
        for how in CONDS[a.arm]:
            truth, cond, refs, tw, base, used = [], [], [], [], [], []
            for w in win.itertuples():
                rec = new[w.rec]
                d = delay_for(rec, how, pop, rest, w.t0)
                k = to_k(d) if a.arm == "align" else int(np.clip(round((d - pop[rec["dataset"]]) * FS), -MARGIN * FS, MARGIN * FS))
                e, p, r = window(rec, w.t0, k)
                beats = rec["up"] - d - w.t0
                truth.append(e); cond.append(p); refs.append(r); tw.append(tpl[rec["dataset"]]); used.append(1000 * d)
                base.append(synth(beats[(beats >= 0) & (beats < WIN)], tw[-1]))
            c = torch.from_numpy(np.array(cond, np.float32))[:, None].to(dev)
            if a.model == "beat":
                lam = np.concatenate([log_intensity(ema, c[i:i + 512]).exp()[:, 0].cpu().numpy() for i in range(0, len(c), 512)])
                res = ex.map(beat_job, [(lam[j], truth[j], refs[j], tw[j], j) for j in range(len(c))], chunksize=8)
            else:
                S = np.zeros((len(c), max(ns), N), np.float32)
                for n in range(max(ns)):
                    for i in range(0, len(c), 512):
                        S[i:i + 512, n] = generate(a.model, ema, c[i:i + 512], steps, noise[i:i + 512, n])[0][:, 0].cpu().numpy()
                res = ex.map(score, [(S[j], truth[j], refs[j], ns) for j in range(len(c))], chunksize=8)
            out_rows = [(a.model, res)]
            if a.model == "reg":  # the baseline does not depend on the network: saved once per arm and fold
                out_rows.append(("template", ([r] for r in ex.map(point_job, zip(base, truth, refs), chunksize=32))))
            for label, it in out_rows:
                for w, d, rs in zip(win.itertuples(), used, it):
                    rows += [{"model": label, "arm": a.arm, "delay": how, "fold": a.fold, "seed": 0, "subject": w.subject, "dataset": w.dataset,
                              "activity": w.activity, "record": w.record, "t0": w.t0, "delay_ms": d, "true_delay_ms": 1000 * new[w.rec]["delay"], "pop_delay_ms": 1000 * pop[w.dataset],
                              "matched_share": new[w.rec]["matched_share"], **r} for r in rs if r["n"] in (1, N_MEDOID)]
            print(f"{name} {how}: scored", flush=True)
    pd.DataFrame(rows).to_csv(out / f"windows_{name}.csv.gz", index=False)
    pd.DataFrame(log).to_csv(out / f"loss_{name}.csv", index=False)
    json.dump({"name": name, "iters": a.iters, "train_s": train_s, "device": dev, "pop_delay_s": pop, "new_people": sorted({r["subject"] for r in new}),
               "windows": len(win), "limit": a.limit}, open(out / f"meta_{name}.json", "w"), indent=1)


def implied_delay(d):
    """Does the network read the delay of a new person from the PPG? Arm none, nothing given: a beat drawn err_ms after
    the true R means an implied delay of (true - err). Per record, beats within 150 ms of a true R only, which alone
    keeps the error small (an untrained network gets 23-34 ms): descriptive only, the decision is F1 at 50 ms."""
    q = d[(d.arm == "none") & (d.delay == "none") & (d.n == 1) & (d.matched_share >= 0.8)]
    g = q.groupby(["model", "dataset", "subject", "record"]).agg(true=("true_delay_ms", "first"), pop=("pop_delay_ms", "first"),
                                                                 err=("err_ms", "median"), f1=("f1_50ms", "mean")).reset_index()
    g["implied"] = g.true - g.err
    g["pop_err"], g["net_err"] = (g.true - g["pop"]).abs(), g.err.abs()
    out = g.groupby(["model", "dataset"]).apply(lambda x: pd.Series({
        "records": len(x), "r": x.true.corr(x.implied), "mae_net": x.net_err.mean(), "mae_pop": x.pop_err.mean(),
        "f1_50": x.f1.mean()}), include_groups=False)
    return g, out


def summary(a):
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    res = Path(a.results) / "align"
    files = sorted(glob.glob(str(res / "windows_*.csv.gz")))
    d = pd.concat([pd.read_csv(f, dtype={"subject": str}) for f in files], ignore_index=True)
    # template: "none" and "pop" are the same thing; keep the copy of the arm align
    d = d[(d.model != "template") | (d.arm == "align")]
    for c in ("cal_num", "cal_den", "found"):
        if c not in d:
            d[c] = np.nan
    print(f"{len(files)} of 18 runs, {d.subject.nunique()} people, {d.groupby(['record', 't0']).ngroups} windows")
    cols, keys = ["f1_50ms", "f1_150ms", "pearson", "rmse", "hr_err", "qrs_amp_ratio", "abs_err_ms", "es", "found"], ["model", "arm", "delay", "n"]
    per = per_person(d, cols, keys)
    tab = per.groupby(keys).mean()
    tab.to_csv(res / "summary.csv")
    print("\n== mean over people (n = 10: medoid of 10 samples)"); print(tab.drop(columns="abs_log2C").round(3).to_string())
    for part in ("dataset", "activity"):
        print(f"\n== F1 at 50 ms / r by {part}")
        q = per_person(d, cols, [part] + keys).groupby([part] + keys)[["f1_50ms", "pearson"]].mean().unstack(part)
        print(q.round(3).to_string())
    g, imp = implied_delay(d)
    g.to_csv(res / "implied_delay.csv", index=False)
    print("\n== delay of a new person implied by the network's beats, nothing given (ms)"); print(imp.round(2).to_string())
    main_n, out = {"fm": N_MEDOID, "beat": 1, "reg": 1}, []
    pairs = []
    for m, n in main_n.items():
        al, no = (lambda h: (m, "align", h, n)), (lambda h: (m, "none", h, n))
        pairs += [("1 personal delay helps", al("calib"), no("none")), ("1 one calibration at rest", al("calib1"), no("none")),
                  ("2 aligned training needed", al("calib"), no("calib")), ("3 network vs template", al("calib"), ("template", "align", "calib", 1)),
                  ("left to the true delay", al("oracle"), al("calib")), ("pop delay only", al("pop"), no("none"))]
    pairs += [("5 generator vs beat network", ("fm", "align", "calib", N_MEDOID), ("beat", "align", "calib", N_MEDOID))]
    have = set(per.index.droplevel("subject"))
    for q, x, y in pairs:
        if x in have and y in have:
            out += [{"question": q, "a": "/".join(map(str, x)), "minus": "/".join(map(str, y)), **r}
                    for r in paired(per, x, y, ["f1_50ms", "pearson", "es"] if x[3] == y[3] else ["f1_50ms", "pearson"])]
    by_ds = per_person(d, cols, ["dataset"] + keys)
    for ds in sorted(d.dataset.unique()):  # question 4: F1 needs no pairing of beats within 150 ms, unlike implied_delay
        p, y = by_ds.loc[ds], ("template", "align", "pop", 1)
        for m, n in main_n.items():
            x = (m, "none", "none", n)
            if x in set(p.index.droplevel("subject")) and y in set(p.index.droplevel("subject")):
                out += [{"question": f"4 reads the delay, {ds}", "a": "/".join(map(str, x)), "minus": "/".join(map(str, y)), **r}
                        for r in paired(p, x, y, ["f1_50ms"])]
    out = pd.DataFrame(out)
    out.to_csv(res / "paired.csv", index=False)
    print("\n== paired by person, 95% CI (f1, r: higher is better; es: lower is better)"); print(out.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True, choices=list(STEPS))
    r.add_argument("--arm", required=True, choices=list(CONDS))
    r.add_argument("--fold", type=int, required=True)
    r.add_argument("--iters", type=int, default=30000)
    r.add_argument("--work", default=str(EXP / "work"))
    r.add_argument("--runs", default=str(EXP / "runs"))
    r.add_argument("--out", default=str(EXP / "results/align"))
    r.add_argument("--limit", type=int, default=0, help="only this many windows (code test)")
    r.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    s = sub.add_parser("summary")
    s.add_argument("--results", required=True)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else summary(a)


if __name__ == "__main__":
    main()
