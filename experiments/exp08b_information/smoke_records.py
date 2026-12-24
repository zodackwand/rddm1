# Local test only: exp08 prep.py --synthetic with more fake people (the validation rule needs > 6 CapnoBase-like
# training people). prep.py itself is not changed; its synthetic_jobs is wrapped.
#   python smoke_records.py --out .smoke/work --results .smoke/res
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exp08_flow_uncertainty"))
import prep  # noqa: E402

_orig = prep.synthetic_jobs
prep.synthetic_jobs = lambda: _orig(n_people=40, dur=240.0)
if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--synthetic", "--workers", "4"] + sys.argv[1:]
    prep.main()
