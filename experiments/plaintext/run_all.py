"""
One command that reproduces every plaintext experiment and the report.

    .venv/bin/python experiments/plaintext/run_all.py            # full: about 15 minutes on 3 CPU threads
    .venv/bin/python experiments/plaintext/run_all.py --quick    # 1 seed, a few settings: about 2 minutes, writes to .../quick/

Stages (each is also a stand-alone script):
  1. run_multiseed.py   ANN, SNN (STDP + readout) and control for seeds 0-4            -> multiseed.json, models/
  2. run_puzzle.py      why the control gave 55.68 % on seed 0 and seed 1               -> puzzle.json
  3. run_sensitivity.py STDP sensitivity on seed 0 (11 extra runs)                       -> sensitivity.json
  4. run_fixedpoint.py  16-fractional-bit fixed-point forward pass, full test set       -> fixedpoint.json
  5. make_report.py     docs/reports/plaintext.md (quick: results/experiments/plaintext/quick/report.md)

Outputs go to results/experiments/plaintext/. The dashboard folders (results/ann, stdp, readout, mpc) and the config are never written.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_report      # noqa: E402
import run_fixedpoint   # noqa: E402
import run_multiseed    # noqa: E402
import run_puzzle       # noqa: E402
import run_sensitivity  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="1 seed and reduced sub-studies, for testing")
    ap.add_argument("--threads", type=int, default=3, help="torch CPU threads (the project rule is at most 3; results differ slightly with other counts)")
    args = ap.parse_args(argv)
    flags = (["--quick"] if args.quick else []) + ["--threads", str(args.threads)]
    t0 = time.time()
    for name, mod in (("multiseed", run_multiseed), ("puzzle", run_puzzle), ("sensitivity", run_sensitivity), ("fixedpoint", run_fixedpoint)):
        t = time.time()
        print(f"\n===== {name} =====", flush=True)
        mod.main(flags)
        print(f"===== {name} done in {time.time() - t:.0f} s =====", flush=True)
    print("\n===== report =====")
    make_report.main(["--quick"] if args.quick else [])
    print(f"all done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
