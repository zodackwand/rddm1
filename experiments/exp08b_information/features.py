# Exp 08b stage 2, step 1 (GPU): frozen foundation-model features for every stage-2 window.
#   python features.py --work ../exp08_flow_uncertainty/work --fm work/fm --out work/features
# Input to both models: 10 s of PPG centred on the 4 s window (window centre +- 5 s, zero-padded outside the record),
# z-scored, resampled 128 -> 125 Hz (1250 samples), as both models were pretrained on 10 s at 125 Hz with z-scoring.
# The PPG is exp08's stored PPG (band-pass 0.5-8 Hz, polarity fixed per dataset); PaPaGei used 0.5-12 Hz, AnyPPG
# 0.5-8 Hz in pretraining. Saved per model: 'pooled' (the released embedding after temporal averaging, 512) and
# 'seq' (the last feature map before the averaging, 512 x T), float16, rows = work/stage2_windows.csv.
import argparse
import importlib.util
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infolib import all_windows, ppg_window  # noqa: E402

CTX = 1280  # 10 s at 128 Hz


def load_module(path, name, stubs=()):
    """Import one model file directly (not its package); modules it imports only for plotting or progress bars are
    stubbed if missing in our venv."""
    fake = []
    for s in stubs:
        try:
            __import__(s)
        except ImportError:
            m = types.ModuleType(s)
            m.__getattr__ = lambda attr: (lambda *a, **k: None)
            sys.modules[s] = m
            fake.append(s)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for s in fake:  # torch looks through sys.modules later and fails on a stub
        del sys.modules[s]
    return mod


def papagei(fm, dev):
    mod = load_module(fm / "papagei-foundation-model/models/resnet.py", "papagei_resnet",
                      stubs=("tqdm", "sklearn", "sklearn.metrics", "matplotlib", "matplotlib.pyplot"))
    net = mod.ResNet1DMoE(in_channels=1, base_filters=32, kernel_size=3, stride=2, groups=1, n_block=18,
                          n_classes=512, n_experts=3)
    sd = torch.load(fm / "papagei_s.pt", map_location="cpu", weights_only=True)
    net.load_state_dict({(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()})
    net.to(dev).eval()
    store = {}
    net.final_relu.register_forward_hook(lambda m, i, o: store.__setitem__("seq", o.detach().clone()))

    def run(x):
        out = net(x)
        return out[0], store["seq"]  # out[0]: the released 512-d embedding (dense layer after averaging)
    return run


def anyppg(fm, dev):
    mod = load_module(fm / "AnyPPG/load_anyppg/resnet1d.py", "anyppg_resnet1d")
    net = mod.Net1D(in_channels=1, base_filters=64, ratio=1.0, filter_list=[64, 160, 160, 400, 400, 512],
                    m_blocks_list=[2, 2, 2, 3, 3, 1], kernel_size=3, stride=2, groups_width=16, use_bn=True,
                    use_do=True, verbose=False)
    net.load_state_dict(torch.load(fm / "AnyPPG/load_anyppg/anyppg_ckpt.pth", map_location="cpu", weights_only=True))
    net.to(dev).eval()
    store = {}
    net.stage_list[-1].register_forward_hook(lambda m, i, o: store.__setitem__("seq", o.detach().clone()))

    def run(x):
        out = net(x)  # = mean over time of the last stage
        return out, store["seq"]
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="exp08 work dir with records.pkl and test_windows.csv")
    ap.add_argument("--fm", required=True, help="dir made by run.sh download")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="papagei,anyppg")
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    out, fm = Path(a.out), Path(a.fm)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    records = pickle.load(open(Path(a.work) / "records.pkl", "rb"))["records"]
    W = all_windows(records, a.work)
    W.to_csv(out / "stage2_windows.csv", index=False)
    X = np.stack([resample_poly(ppg_window(records[w.rec], w.t0, CTX), 125, 128) for w in W.itertuples()]).astype(np.float32)
    X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
    print(f"{len(W)} windows, input {X.shape}, device {dev}", flush=True)
    for name in a.models.split(","):
        run = {"papagei": papagei, "anyppg": anyppg}[name](fm, dev)
        pooled, seq = [], []
        with torch.inference_mode():
            for i in range(0, len(X), a.batch):
                p, s = run(torch.from_numpy(X[i:i + a.batch, None]).to(dev))
                pooled.append(p.float().cpu().numpy().astype(np.float16))
                seq.append(s.float().cpu().numpy().astype(np.float16))
        pooled, seq = np.concatenate(pooled), np.concatenate(seq)
        np.savez(out / f"{name}.npz", pooled=pooled, seq=seq)
        print(f"{name}: pooled {pooled.shape}, seq {seq.shape} (before temporal averaging)", flush=True)


if __name__ == "__main__":
    main()
