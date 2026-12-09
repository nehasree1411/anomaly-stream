"""Sample `docker stats` (CPU %, memory) of the compose containers into a CSV while an experiment runs.

    python scripts/log_docker_stats.py --seconds 300 --out results/docker_stats.csv
"""
import argparse
import csv
import subprocess
import time
from datetime import datetime, timezone


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=300)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--out", default="results/docker_stats.csv")
    a = ap.parse_args()
    t_end = time.time() + a.seconds
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ts_utc", "container", "cpu_percent", "mem_usage", "mem_percent"])
        while time.time() < t_end:
            out = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.Name}},{{.CPUPerc}},{{.MemUsage}},{{.MemPerc}}"],
                                 capture_output=True, text=True).stdout
            ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
            for line in out.strip().splitlines():
                name, cpu, mem, memp = line.split(",", 3)
                w.writerow([ts, name, cpu.rstrip("%"), mem.split("/")[0].strip(), memp.rstrip("%")])
            f.flush()
            time.sleep(a.interval)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
