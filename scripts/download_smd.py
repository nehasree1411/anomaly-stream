"""Download the Server Machine Dataset (SMD) from the OmniAnomaly repository.

    python scripts/download_smd.py                 # the 3 default machines
    python scripts/download_smd.py --machines all  # all 28 machines
"""
import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import config as C  # noqa: E402

BASE = "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machines", default=",".join(C.MACHINES), help="comma list or 'all'")
    args = ap.parse_args()
    machines = C.ALL_MACHINES if args.machines == "all" else args.machines.split(",")
    for m in machines:
        for split in ("train", "test", "test_label"):
            dest = C.DATA_DIR / split / f"{m}.txt"
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading {split}/{m}.txt")
            urllib.request.urlretrieve(f"{BASE}/{split}/{m}.txt", dest)
    print("done ->", C.DATA_DIR)


if __name__ == "__main__":
    main()
