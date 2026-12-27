# The toy of exp08 needed 0.47 s per iteration, more than the 6 times larger net on 4 times longer signals. The reason is not
# known; one candidate is the convolution algorithm cuDNN picks for very short signals. Every setting gives the same maths, so
# each job times a few real steps and keeps the fastest one. The timing is printed.
import time

import torch


def pick_backend(step, n=15):
    """step(): one training step on a throw-away net. Sets the fastest cuDNN mode; does nothing without a GPU."""
    if not torch.cuda.is_available():
        return "cpu"
    res = {}
    for name, (on, bench) in {"default": (True, False), "benchmark": (True, True), "no cudnn": (False, False)}.items():
        torch.backends.cudnn.enabled, torch.backends.cudnn.benchmark = on, bench
        for k in range(n + 3):
            if k == 3:
                torch.cuda.synchronize(); t = time.time()
            step()
        torch.cuda.synchronize()
        res[name] = ((time.time() - t) / n, on, bench)
    best = min(res, key=lambda k: res[k][0])
    _, torch.backends.cudnn.enabled, torch.backends.cudnn.benchmark = res[best]
    print("s per step:", {k: round(v[0], 4) for k, v in res.items()}, "->", best, flush=True)
    return best
