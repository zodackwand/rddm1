# Exp 10: does the delay predicted from the PPG improve the ECG of a new person? Rules in README.md.
#   python e10.py prep     CPU   20 s pieces of ECG and PPG around the minutes of Exp 09
#   python e10.py run --model fm --arm align --seed 0      GPU   trains one network and scores it on the test people
#   python e10.py transfer                                  the delay net of Exp 09 on PTT-PPG and CapnoBase, untouched
#   python e10.py summary --results results                 laptop
# The PPG of every arm is first moved by the median delay of the training people (the monitor adds about 0.5 s).
# arm none:  nothing more.  arm align: moved by the delay of that minute (from the ECG in training). At test:
#   pop   the median delay        pred  Exp 09 net, from the same 10 s of PPG        true  from the person's ECG: ceiling
# The networks see 10 s, like the delay net; the scores use the middle 4 s.
import argparse
import json
import math
import os
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp08_flow_uncertainty"))
import common  # noqa: E402
from common import FS, N, TEMPLATE, UNet1D, synth, window_metrics, zs  # noqa: E402
from fast import pick_backend  # noqa: E402
from table import N_MEDOID, paired, per_person, score  # noqa: E402
from train import BATCH, EMA, LR, NETS, NOISE_SEED, WARMUP, generate, loss_fn  # noqa: E402
sys.path.append(str(HERE.parent / "vitaldb"))
sys.path.append(str(HERE.parent / "exp09_delay_vitaldb"))
import fit as e9  # noqa: E402
import sync_check as sc  # noqa: E402

if 0.025 not in common.TOLS:
    common.TOLS.insert(0, 0.025)      # window_metrics reads this list
CHUNK, CTX, PAD = 20.0, 1280, 0.25    # s; samples (10 s); s of PPG kept on both sides for the shift
NPAD, NCH = int(PAD * FS), int(CHUNK * FS)
CROP0 = (CTX - N) // 2                # the scored 4 s inside the 10 s
PIECES = {"train": 20, "val": 4, "test": 6}
DROP = ("implausible_delay", "beat_ambiguous", "low_quality", "too_few_blocks", "error")   # as in Exp 09
ITERS, VAL_EVERY, STEPS = 20000, 1000, {"reg": 0, "fm": 5}
CONDS = {"none": ["none"], "align": ["pop", "pred", "true"]}
HELPS, NO_GAIN = 0.05, 0.02           # F1 at 25 ms


# ------------------------------------------------------------------ prep
def one(a):
    path, split, lag0 = a
    warnings.filterwarnings("ignore")
    try:
        row, blocks = sc.check(path)
        if blocks is None or any(f in DROP for f in str(row["flags"]).split(",")):
            return []
        d = sc.load(path)
        (ecg, fs, st_e), (ppg, _, st_p) = d["ecg_ii"], d["pleth"]
        k = int(round((st_e - st_p) * fs))
        ecg, ppg = (ecg, ppg[k:]) if k > 0 else (ecg[-k:] if k < 0 else ecg, ppg)
        n = min(len(ecg), len(ppg))
        ecg, be = sc.fill(ecg[:n]); ppg, bp = sc.fill(ppg[:n])
        bad = be | bp | np.array(sc.flat_mask(ppg, fs)) | np.array(sc.flat_mask(ecg, fs))
        ef = sc.bp(ecg, fs, 0.5, 40)
        e1, p1 = sc.to_fs(ef, fs), sc.to_fs(sc.bp(ppg, fs, 0.5, 8), fs)
        r, up = sc.r_peaks(ef, fs), sc.ppg_upstrokes(p1, FS)
        ok = lambda t: ~bad[np.clip((np.asarray(t) * fs).astype(int), 0, n - 1)]
        r, up = r[ok(r)], up[ok(up)]
        rm, dl = sc.match(r, up, row["lag0_ms"] / 1000, sc.MATCH_TOL)
        rng, v, out = np.random.default_rng([10, row["caseid"]]), blocks[blocks.valid], []
        for i in rng.permutation(len(v)):
            t0 = v.iloc[i].t_min * 60 - sc.BLOCK / 2
            x = dl[(rm >= t0) & (rm < t0 + sc.BLOCK)]
            s = int((t0 + rng.uniform(0, sc.BLOCK - CHUNK)) * FS)        # first ECG sample at 128 Hz
            lo = s + int(round(lag0 * FS)) - NPAD
            e, p = e1[s:s + NCH], p1[max(lo, 0):lo + NCH + 2 * NPAD]
            a0, a1 = int(s / FS * fs), int((max(lo, s) + NCH + 2 * NPAD) / FS * fs)
            if len(x) < 20 or lo < 0 or len(e) < NCH or len(p) < NCH + 2 * NPAD or a1 > n or bad[a0:a1].any() or e.std() < 1e-9 or p.std() < 1e-9:
                continue
            t = s / FS
            out.append({"caseid": row["caseid"], "t0": t, "delay_ms": 1000 * float(np.median(x)), "ecg": zs(e).astype(np.float16), "ppg": zs(p).astype(np.float16),
                        "r": r[(r >= t) & (r < t + CHUNK)] - t, "up": up[(up >= t + lag0 - PAD) & (up < t + CHUNK + lag0 + PAD)] - t})
            if len(out) == PIECES[split]:
                break
        return out
    except Exception as e:
        print(f"{Path(path).name}: {type(e).__name__}: {e}", flush=True)
        return []


def prep(a):
    work = Path(a.work); work.mkdir(parents=True, exist_ok=True)
    cases = pd.read_csv(Path(a.data) / "exp09_cases.csv")
    cases = cases[cases.split.isin(PIECES)]
    b = pd.read_csv(Path(a.work9) / "blocks_train.csv")
    lag0 = float(b.groupby("caseid").delay_ms.median().median()) / 1000   # the constant of Exp 09
    jobs = [(str(Path(a.data) / f"{c:04d}.npz"), s, lag0) for c, s in zip(cases.caseid, cases.split)]
    jobs = [j for j in jobs if Path(j[0]).exists()]
    out = {s: [] for s in PIECES}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (j, o) in enumerate(zip(jobs, ex.map(one, jobs)), 1):
            out[j[1]] += o
            if i % 200 == 0:
                print(f"[{i}/{len(jobs)}]", flush=True)
    for s, o in out.items():
        pickle.dump({"lag0": lag0, "ecg": np.stack([x.pop("ecg") for x in o]), "ppg": np.stack([x.pop("ppg") for x in o]), "meta": o},
                    open(work / f"{s}.pkl", "wb"), protocol=4)
        print(f"{s}: {len({x['caseid'] for x in o})} people, {len(o)} pieces of {CHUNK:.0f} s, median delay {lag0:.3f} s")


# ------------------------------------------------------------------ windows
def cut(D, i, start, extra):
    """10 s of ECG from sample `start` of piece i, and the PPG that belongs to it if the delay is lag0 + extra (s)."""
    e = D["ecg"][i, start:start + CTX].astype(np.float64)
    x = start + NPAD + np.clip(extra, -PAD, PAD) * FS + np.arange(CTX)
    p = np.interp(x, np.arange(D["ppg"].shape[1]), D["ppg"][i].astype(np.float64))
    return zs(e).astype(np.float32), zs(p).astype(np.float32)


def extra_of(D, i, arm):
    return D["meta"][i]["delay_ms"] / 1000 - D["lag0"] if arm == "align" else 0.0


def make_batch(D, idx, starts, arm):
    x = [cut(D, i, s, extra_of(D, i, arm)) for i, s in zip(idx, starts)]
    return (torch.from_numpy(np.stack([v[k] for v in x]))[:, None] for k in (0, 1))


def mean_beat(D, people=400):
    h0, h1 = int(round(-TEMPLATE[0] * FS)), int(round(TEMPLATE[1] * FS))
    seg = []
    for i in range(0, len(D["meta"]), max(len(D["meta"]) // people, 1)):
        e = zs(D["ecg"][i].astype(np.float64))
        seg += [e[c - h0:c + h1] for c in np.round(D["meta"][i]["r"] * FS).astype(int) if c >= h0 and c + h1 <= NCH]
    return np.mean(seg, axis=0)


def point(a):
    y, truth, ref = a
    m, err = window_metrics(y.astype(float), truth.astype(float), ref)
    return [{"n": 1, **m, "abs_err_ms": float(np.mean(np.abs(err))) if err else np.nan, "es": m["rmse"]}]


def scored(a):
    try:
        return score(a)
    except Exception:           # a window without a usable beat in the truth
        return []


# ------------------------------------------------------------------ run
def predict_delay(D, work9, dev):
    """Exp 09 net on the PPG as recorded (moved by the constant only): ms per piece."""
    M = pickle.load(open(Path(work9) / "models.pkl", "rb"))
    x = np.stack([cut(D, i, (NCH - CTX) // 2, 0.0)[1] for i in range(len(D["meta"]))])
    P = []
    for st in M["net"]:
        net = e9.Net().to(dev); net.load_state_dict(st)
        P.append(e9.net_predict(net, x, dev) * M["scale"][1] + M["scale"][0])
    return np.mean(P, axis=0)


def run(a):
    name, res = f"{a.model}_{a.arm}_s{a.seed}", Path(a.results)
    res.mkdir(parents=True, exist_ok=True)
    if (res / f"windows_{name}.csv.gz").exists():
        return print(f"{name}: done already")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.need_gpu and dev != "cuda":
        raise SystemExit("no GPU")
    load = lambda s: pickle.load(open(Path(a.work) / f"{s}.pkl", "rb"))
    D, V = load("train"), load("val")
    assert not {m["caseid"] for m in D["meta"]} & {m["caseid"] for m in V["meta"]}
    new = lambda: UNet1D(*NETS[a.net]).to(dev)
    rng = np.random.default_rng(1000 + a.seed)
    draw = lambda: [t.to(dev, non_blocking=True) for t in make_batch(D, rng.integers(0, len(D["meta"]), BATCH), rng.integers(0, NCH - CTX + 1, BATCH), a.arm)]
    probe, pb = new(), draw()
    pick_backend(lambda: loss_fn(a.model, probe, *pb)[0].backward(), 5)
    del probe
    torch.manual_seed(a.seed)
    net, ema = new(), new()
    ema.load_state_dict(net.state_dict()); ema.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / WARMUP) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.iters) / a.iters))))
    vi = np.linspace(0, len(V["meta"]) - 1, min(1024, len(V["meta"]))).astype(int)
    vx, vc = make_batch(V, vi, [(NCH - CTX) // 2] * len(vi), a.arm)
    g = torch.Generator().manual_seed(99)
    ve, vt = torch.randn(vx.shape, generator=g), torch.rand(len(vx), generator=g) * 0.98 + 0.01

    @torch.no_grad()
    def val_loss():
        tot = 0.0
        for i in range(0, len(vx), 256):
            x, c, e, t = (q[i:i + 256].to(dev) for q in (vx, vc, ve, vt))
            if a.model == "reg":
                z = torch.zeros(len(x), device=dev); tot += float(((ema(torch.zeros_like(x), c, z, z) - x) ** 2).sum())
            else:
                k = t[:, None, None]; tot += float(((ema((1 - k) * x + k * e, c, t, t) - (e - x)) ** 2).sum())
        return tot / vx.numel()
    best, state, log, t0 = np.inf, None, [], time.time()
    for it in range(1, a.iters + 1):
        loss, raw = loss_fn(a.model, net, *draw())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - EMA)
        if it % VAL_EVERY == 0 or it == a.iters:
            v = val_loss()
            log.append({"iter": it, "loss": float(raw), "val": v, "s": time.time() - t0})
            print(f"{name} it {it} loss {float(raw):.4f} val {v:.4f} {time.time() - t0:.0f}s", flush=True)
            if v < best:
                best, state, best_it = v, {k: t.detach().cpu().clone() for k, t in ema.state_dict().items()}, it
    ema.load_state_dict(state)
    Path(a.runs).mkdir(parents=True, exist_ok=True); torch.save(state, Path(a.runs) / f"{name}.pt")
    train_s = time.time() - t0

    T = load("test")
    assert not {m["caseid"] for m in T["meta"]} & {m["caseid"] for q in (D, V) for m in q["meta"]}
    ids, start = np.arange(len(T["meta"])), (NCH - CTX) // 2
    if a.limit:
        ids = ids[:a.limit]
    pred, tpl = predict_delay(T, a.work9, dev), mean_beat(D)
    ns, w0 = ([1, N_MEDOID] if a.model == "fm" else [1]), (start + CROP0) / FS
    g = torch.Generator(device=dev).manual_seed(NOISE_SEED)
    noise, rows = torch.randn(len(ids), max(ns), 1, CTX, generator=g, device=dev), []
    with torch.no_grad(), ProcessPoolExecutor(a.workers) as ex:
        for how in CONDS[a.arm]:
            d = np.array([{"none": 1000 * T["lag0"], "pop": 1000 * T["lag0"], "pred": pred[i], "true": T["meta"][i]["delay_ms"]}[how] for i in ids]) / 1000
            q = [cut(T, i, start, x - T["lag0"]) for i, x in zip(ids, d)]
            truth = np.stack([e[CROP0:CROP0 + N] for e, _ in q])
            ref = [T["meta"][i]["r"] - w0 for i in ids]
            ref = [r[(r >= 0) & (r < N / FS)] for r in ref]
            c = torch.from_numpy(np.stack([p for _, p in q]))[:, None].to(dev)
            S = np.zeros((len(ids), max(ns), N), np.float32)
            for k in range(max(ns)):
                for i in range(0, len(ids), 256):
                    y = generate(a.model, ema, c[i:i + 256], STEPS[a.model], noise[i:i + 256, k])[0]
                    S[i:i + 256, k] = y[:, 0, CROP0:CROP0 + N].cpu().numpy()
            sets = [(a.model, ex.map(scored, [(S[j], truth[j], ref[j], ns) for j in range(len(ids))], chunksize=8))]
            if a.model == "reg" and a.arm == "align" and a.seed == 0:
                base = [synth(T["meta"][i]["up"] - x - w0, tpl) for i, x in zip(ids, d)]
                sets.append(("template", ex.map(point, zip(base, truth, ref), chunksize=8)))
            for label, it in sets:
                for i, x, rs in zip(ids, d, it):
                    rows += [{"model": label, "arm": a.arm, "delay": how, "seed": a.seed, "subject": T["meta"][i]["caseid"], "piece": int(i),
                              "delay_ms": 1000 * x, "true_delay_ms": T["meta"][i]["delay_ms"], **r} for r in rs]
    pd.DataFrame(log).to_csv(res / f"loss_{name}.csv", index=False)
    json.dump({"name": name, "device": dev, "iters": a.iters, "best_iter": best_it, "best_val": best, "train_s": train_s, "test_windows": len(ids), "limit": a.limit,
               "train_people": len({m["caseid"] for m in D["meta"]})}, open(res / f"meta_{name}.json", "w"), indent=1)
    pd.DataFrame(rows).to_csv(res / f"windows_{name}.csv.gz", index=False)
    print(f"{name}: finished, best iteration {best_it}, {train_s / 3600:.1f} h", flush=True)


# ------------------------------------------------------------------ step 0
def old_segments(records, k=20):
    """10 s of PPG at regular places of every training record of PTT-PPG and CapnoBase (Exp 08)."""
    X, rows = [], []
    for r in records:
        if r["split"] == "train" and r["dataset"] in ("PTT-PPG", "CAPNO") and np.isfinite(r["delay"]) and r["matched_share"] >= 0.8:
            for s in np.linspace(0, len(r["ppg"]) - CTX - 1, k).astype(int):
                p = np.asarray(r["ppg"][s:s + CTX], float)
                if p.std() > 0:
                    X.append(zs(p).astype(np.float32)); rows.append({"dataset": r["dataset"], "subject": r["subject"], "record": r["record"], "delay_ms": 1000 * r["delay"]})
    return np.stack(X), pd.DataFrame(rows)


def person_corr(d, col, seed=31):
    """Correlation over people between the predicted and the true delay (medians), 95% bootstrap CI."""
    p = d.groupby("subject")[["delay_ms", col]].median().to_numpy()
    rng, f = np.random.default_rng(seed), lambda x: np.corrcoef(x.T)[0, 1] if x.std(0).min() > 0 else np.nan
    bs = [f(p[rng.integers(0, len(p), len(p))]) for _ in range(3000)]
    return f(p), *np.nanpercentile(bs, [2.5, 97.5]), len(p)


def transfer(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, d = old_segments(pickle.load(open(a.records, "rb"))["records"])
    M = pickle.load(open(Path(a.work9) / "models.pkl", "rb"))
    P = []
    for st in M["net"]:
        net = e9.Net().to(dev); net.load_state_dict(st)
        P.append(e9.net_predict(net, X, dev) * M["scale"][1] + M["scale"][0])
    d["net"] = np.mean(P, axis=0)
    Path(a.results).mkdir(parents=True, exist_ok=True)
    d.to_csv(Path(a.results) / "transfer.csv", index=False)
    show_transfer(d)


def show_transfer(d):
    out = {}
    for ds, q in d.groupby("dataset"):
        r, lo, hi, n = person_corr(q, "net")
        out[ds] = lo > 0
        print(f"transfer to {ds}: r over {n} people {r:.2f} [{lo:.2f}, {hi:.2f}] -> {'yes' if lo > 0 else 'not shown'}")
    return out


# ------------------------------------------------------------------ summary
def verdicts(per):
    """per: table of per_person with the index (model, arm, delay, n, subject)."""
    q = {}
    for m, n in (("fm", N_MEDOID), ("reg", 1), ("template", 1)):
        for k, x, y in (("1 predicted - median", ("align", "pred"), ("align", "pop")), ("2 predicted - ordinary network", ("align", "pred"), ("none", "none")),
                        ("left to the true delay", ("align", "true"), ("align", "pred"))):
            i, j = (m, *x, n), (m, *y, n)
            have = set(per.index.droplevel("subject"))
            if i in have and j in have:
                q[m, k] = {r["metric"]: r for r in paired(per, i, j, ["f1_25ms", "f1_50ms", "pearson"] + (["es"] if m == "fm" else []))}
    out = {}
    if ("fm", "1 predicted - median") in q:
        r = q["fm", "1 predicted - median"]["f1_25ms"]
        out["1 does the predicted delay help"] = "yes" if r["lo"] > HELPS else "no" if r["hi"] < HELPS else "undecided"
    if ("fm", "2 predicted - ordinary network") in q:
        r = q["fm", "2 predicted - ordinary network"]["f1_25ms"]
        out["2 better than an ordinary network"] = "yes" if r["lo"] > 0 else "no" if r["hi"] < NO_GAIN else "undecided"
    return q, out


def summary(a):
    pd.set_option("display.width", 220)
    res = Path(a.results)
    if (res / "transfer.csv").exists():
        show_transfer(pd.read_csv(res / "transfer.csv"))
    files = sorted(res.glob("windows_*.csv.gz"))
    print(f"{len(files)} of 12 runs:", [f.name[8:-7] for f in files])
    if not files:
        return
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    for c in ("cal_num", "cal_den", "found"):
        if c not in d:
            d[c] = np.nan
    cols, keys = ["f1_25ms", "f1_50ms", "pearson", "rmse", "hr_err", "abs_err_ms", "es", "found"], ["model", "arm", "delay", "n"]
    per = per_person(d, cols, keys)
    print(f"{d.subject.nunique()} people, {d.piece.nunique()} windows, seeds per arm:", d.groupby(["model", "arm"]).seed.nunique().to_dict())
    print(per.groupby(keys).mean().round(3).to_string())
    q, v = verdicts(per)
    for (m, k), r in q.items():
        print(f"{m:9s} {k:32s}", "  ".join(f"{c} {x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]" for c, x in r.items()))
    if len(files) < 12:
        print("NOT ALL RUNS ARE HERE: the verdicts are preliminary")
    for k, x in v.items():
        print(f"VERDICT {k}: {x}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run", "transfer", "summary"])
    ap.add_argument("--data", default=str(HERE.parent / "vitaldb/data"))
    ap.add_argument("--work", default=str(HERE / "work"))
    ap.add_argument("--work9", default=str(HERE.parent / "exp09_delay_vitaldb/work"))
    ap.add_argument("--records", default=str(HERE.parent / "exp08_flow_uncertainty/work/records.pkl"))
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--model", choices=list(STEPS), default="fm")
    ap.add_argument("--arm", choices=list(CONDS), default="align")
    ap.add_argument("--net", choices=list(NETS), default="big")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=ITERS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--need-gpu", action="store_true")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    a = ap.parse_args()
    {"prep": prep, "run": run, "transfer": transfer, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
