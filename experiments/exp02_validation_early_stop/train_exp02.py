# Exp 02: training with a validation split of subjects and early stopping on the validation heart rate,
# plus optional time-stretch augmentation and a stronger weight decay.
# Models, data loading and the sampler come from the repository root; only the loop is different.
import argparse
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from data import DATASETS, ROOT
from evaluate import CHUNK, ecg_bpm
from train import ConditionNet, TrainStep, build_rddm, generate_ecg, load_split, load_subject_ids, make_scheduler


def pick_val_subjects(subject_ids, fraction, seed):
    # About `fraction` of the train subjects of every dataset (at least one), the same in every run
    val = []
    for name in sorted({s.split("/")[0] for s in np.unique(subject_ids)}):
        subjects = sorted(s for s in np.unique(subject_ids) if s.startswith(name + "/"))
        count = max(1, round(fraction * len(subjects)))
        val += np.random.default_rng(seed).permutation(subjects)[:count].tolist()
    return sorted(val)


def load_data(root, datasets, fraction, seed, windows_per_dataset):
    ids4 = load_subject_ids(root, datasets, "train", 4)
    val_subjects = pick_val_subjects(ids4, fraction, seed)
    keep = torch.from_numpy(~np.isin(ids4, val_subjects))
    train = TensorDataset(*[t[keep] for t in load_split(root, "train", datasets, 4).tensors])

    # Validation uses 8 s windows, like the heart-rate evaluation: evenly spaced inside the validation subjects
    ids8 = load_subject_ids(root, datasets, "train", 8)
    ecg8, ppg8, _ = load_split(root, "train", datasets, 8).tensors
    chosen = []
    for name in datasets:
        pos = np.flatnonzero(np.isin(ids8, val_subjects) & np.char.startswith(ids8, name + "/"))
        chosen += pos[np.linspace(0, len(pos) - 1, min(windows_per_dataset, len(pos))).astype(int)].tolist()
    return train, val_subjects, ecg8[chosen], ppg8[chosen]


@torch.no_grad()
def validate(models, ecg, ppg, device, seed, batch=250):
    rddm, cond_net1, cond_net2 = models
    for m in models:
        m.eval()
    fakes = []
    with torch.random.fork_rng():  # sampling noise must not disturb the training random stream
        torch.manual_seed(seed)
        for part in torch.split(ppg, batch):
            halves = [generate_ecg(rddm, cond_net1, cond_net2, h.to(device)).cpu() for h in torch.split(part, CHUNK, dim=-1)]
            fakes.append(torch.cat(halves, dim=-1))
    for m in models:
        m.train()
    fake = torch.cat(fakes).squeeze(1).numpy().astype(np.float64)
    real = ecg.squeeze(1).numpy().astype(np.float64)
    hr_real = np.array([ecg_bpm(x, clean=False) for x in real])
    hr_fake = np.array([ecg_bpm(x, clean=True) for x in fake])
    ok = (hr_real != -1) & (hr_fake != -1)
    return {
        "val_hr": float(np.abs(hr_real[ok] - hr_fake[ok]).mean()) if ok.any() else float("inf"),
        "val_rmse": float(np.sqrt(np.mean((fake - real) ** 2))),
        "hr_found": float(ok.mean()),
    }


def augment(ecg, ppg, roi, stretch, prob, ppg_noise):
    # Time stretch: a random piece of the window is stretched back to full length, the same for ECG, PPG and ROI.
    # The heart rate drops by up to `stretch`, the beats land elsewhere: it is a window of a different rhythm.
    batch, _, length = ecg.shape
    chosen = torch.rand(batch, device=ecg.device) < prob
    if stretch > 0:
        factor = torch.where(chosen, 1 + stretch * torch.rand(batch, device=ecg.device), torch.ones(batch, device=ecg.device))
        piece = (length - 1) / factor
        start = torch.rand(batch, device=ecg.device) * ((length - 1) - piece)
        pos = start[:, None] + piece[:, None] * torch.linspace(0, 1, length, device=ecg.device)[None]
        grid = torch.stack([pos / (length - 1) * 2 - 1, torch.zeros_like(pos)], dim=-1)[:, None]

        def warp(t, mode):
            return F.grid_sample(t[:, :, None, :], grid, mode=mode, align_corners=True)[:, :, 0, :]

        ecg, ppg, roi = warp(ecg, "bilinear"), warp(ppg, "bilinear"), warp(roi, "nearest")
    if ppg_noise > 0:
        ppg = ppg + ppg_noise * torch.randn_like(ppg) * chosen[:, None, None].float()
    return ecg, ppg, roi


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True, help="checkpoint directory")
    parser.add_argument("--results", required=True, help="folder for val_log.jsonl, val_subjects.json, best.json")
    parser.add_argument("--data-root", default=str(ROOT))
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--n-epoch", type=int, default=300, help="upper limit, early stopping usually ends sooner")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--t-max", type=int, default=1000, help="cosine length in epochs (authors' code: 1000)")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--stretch", type=float, default=0.0, help="largest time stretch, 0.25 = up to 25% slower")
    parser.add_argument("--stretch-prob", type=float, default=0.5, help="share of windows that are augmented")
    parser.add_argument("--ppg-noise", type=float, default=0.0, help="std of Gaussian noise added to the PPG of augmented windows")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--val-every", type=int, default=10)
    parser.add_argument("--val-windows", type=int, default=100, help="8 s validation windows per dataset")
    parser.add_argument("--patience", type=int, default=6, help="validations without improvement before stopping")
    parser.add_argument("--seed", type=int, default=31)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if "SLURM_JOB_ID" in os.environ and device != "cuda":
        raise RuntimeError("no GPU available in a Slurm job, refusing to train on CPU")

    path, results = Path(args.path), Path(args.results)
    path.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    if (results / "stopped.flag").exists():
        print("already finished, see best.json", flush=True)
        return
    print(f"device {device}, {vars(args)}", flush=True)

    train, val_subjects, val_ecg, val_ppg = load_data(args.data_root, args.datasets, args.val_fraction, args.seed, args.val_windows)
    json.dump(val_subjects, open(results / "val_subjects.json", "w"), indent=1)
    print(f"train windows {len(train)}, validation subjects {len(val_subjects)}, validation windows {len(val_ecg)}", flush=True)

    workers = max(0, int(os.environ.get("SLURM_CPUS_PER_TASK", 1)) - 1)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=workers, pin_memory=device == "cuda", persistent_workers=workers > 0)

    rddm = build_rddm().to(device)
    cond_net1, cond_net2 = ConditionNet().to(device), ConditionNet().to(device)
    step_model = TrainStep(rddm, cond_net1, cond_net2)
    optim = torch.optim.AdamW(step_model.parameters(), lr=1e-4, weight_decay=args.weight_decay)
    scheduler = make_scheduler(optim, 20, args.t_max)

    start_epoch, best = 0, {"val_hr": float("inf"), "epoch": None, "bad": 0}
    last_path = path / "last.pt"
    if last_path.exists():  # resume after the Slurm time limit
        ckpt = torch.load(last_path, map_location=device)
        rddm.load_state_dict(ckpt["rddm"])
        cond_net1.load_state_dict(ckpt["cond_net1"])
        cond_net2.load_state_dict(ckpt["cond_net2"])
        optim.load_state_dict(ckpt["optim"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, best = ckpt["epoch"] + 1, ckpt["best"]
        print(f"Resumed from epoch {ckpt['epoch']}, best so far {best}", flush=True)

    for epoch in range(start_epoch, args.n_epoch):
        torch.manual_seed(args.seed * 1000 + epoch)
        step_model.train()
        lr = optim.param_groups[0]["lr"]
        totals, steps, started = torch.zeros(2, device=device), 0, time.time()
        for batch in loader:
            ecg, ppg, roi = [t.to(device, non_blocking=True) for t in batch]
            if args.stretch > 0 or args.ppg_noise > 0:
                ecg, ppg, roi = augment(ecg, ppg, roi, args.stretch, args.stretch_prob, args.ppg_noise)
            optim.zero_grad()
            ddpm_loss, region_loss = step_model(ecg, ppg, roi)
            (100 * ddpm_loss + region_loss).backward()
            optim.step()
            totals += torch.stack([ddpm_loss.detach(), region_loss.detach()])
            steps += 1
        ddpm_mean, region_mean = (totals / steps).tolist()
        if not math.isfinite(ddpm_mean + region_mean):
            raise RuntimeError(f"loss is not finite at epoch {epoch}, last.pt keeps the previous epoch")
        scheduler.step()
        print(f"epoch {epoch} lr {lr:.2e} ddpm {ddpm_mean:.4f} region {region_mean:.4f} epoch_min {(time.time() - started) / 60:.1f}", flush=True)

        stop = False
        if (epoch + 1) % args.val_every == 0:
            val = validate((rddm, cond_net1, cond_net2), val_ecg, val_ppg, device, args.seed)
            improved = val["val_hr"] < best["val_hr"]
            if improved:
                for old in path.glob(f"*_epoch{best['epoch']}.pth") if best["epoch"] is not None else []:
                    old.unlink()
                best = {"val_hr": val["val_hr"], "epoch": epoch, "bad": 0}
                torch.save(rddm.state_dict(), path / f"RDDM_epoch{epoch}.pth")
                torch.save(cond_net1.state_dict(), path / f"ConditionNet1_epoch{epoch}.pth")
                torch.save(cond_net2.state_dict(), path / f"ConditionNet2_epoch{epoch}.pth")
                json.dump(best, open(results / "best.json", "w"))
            else:
                best["bad"] += 1
            row = {"epoch": epoch, "ddpm": ddpm_mean, "region": region_mean, **val, "best": improved}
            with open(results / "val_log.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            verdict = "BEST" if improved else "no improvement %d/%d" % (best["bad"], args.patience)
            print(f"validation epoch {epoch} hr {val['val_hr']:.2f} rmse {val['val_rmse']:.4f} {verdict}", flush=True)
            stop = best["bad"] >= args.patience

        state = {"rddm": rddm.state_dict(), "cond_net1": cond_net1.state_dict(), "cond_net2": cond_net2.state_dict(),
                 "optim": optim.state_dict(), "scheduler": scheduler.state_dict(), "epoch": epoch, "best": best}
        torch.save(state, str(last_path) + ".tmp")
        os.replace(str(last_path) + ".tmp", last_path)
        if stop:
            print(f"early stopping at epoch {epoch}, best epoch {best['epoch']} (validation hr {best['val_hr']:.2f})", flush=True)
            break

    if best["epoch"] is None:  # n_epoch shorter than val_every: keep the last epoch
        best = {"val_hr": None, "epoch": epoch, "bad": 0}
        torch.save(rddm.state_dict(), path / f"RDDM_epoch{epoch}.pth")
        torch.save(cond_net1.state_dict(), path / f"ConditionNet1_epoch{epoch}.pth")
        torch.save(cond_net2.state_dict(), path / f"ConditionNet2_epoch{epoch}.pth")
        json.dump(best, open(results / "best.json", "w"))
    (results / "stopped.flag").write_text("done\n")


if __name__ == "__main__":
    main()
