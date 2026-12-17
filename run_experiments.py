import argparse
import sys

sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

from kopaonik.data import load_data
from kopaonik.experiments import run_all
from kopaonik.report import write_report

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results", help="output folder (default: results)")
    ap.add_argument("--no-maps", action="store_true", help="skip per-scenario route maps")
    args = ap.parse_args()
    data = load_data()
    res = run_all(data, Path(args.out), maps=not args.no_maps)
    print(f"Report written to {write_report(res, Path(args.out), data)}")
