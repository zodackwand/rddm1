"""Two-step MeanFlow toy: every verdict on made-up results with a known answer."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp08_flow_uncertainty"))
from toy2 import verdicts  # noqa: E402

GOOD, FLAT, NARROW = (1.02, 5.9), (0.61, 4.6), (0.91, 4.7)


def table(mfp=GOOD, mf=NARROW, fm=FLAT, last=None):
    r = [dict(model=m, seed=s, steps=2, height_mean=h, spread_within_cue=w) for m, (h, w) in (("mfp", mfp), ("mf", mf), ("fm", fm)) for s in (1, 2, 3)]
    if last:
        r[2].update(height_mean=last[0], spread_within_cue=last[1])   # mfp, seed 3
    return pd.DataFrame(r)


@pytest.mark.parametrize("d,want,weight", [
    (table(), "yes", True),
    (table(last=(0.85, 5.9)), "no: MeanFlow passes on 2", True),      # one low seed is enough for a no
    (table(last=(1.15, 5.9)), "no: MeanFlow passes on 2", True),      # too high is a miss too
    (table(last=(1.0, 6.8)), "no: MeanFlow passes on 2", True),
    (table(fm=GOOD), "no gain", True),
    (table(mf=(1.0, 6.05)), "yes", False),
    (table().iloc[:-1], "incomplete", None)])
def test_verdicts(d, want, weight):
    v, w = verdicts(d)
    assert v.startswith(want) and w is weight
