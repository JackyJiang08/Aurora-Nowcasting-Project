#!/usr/bin/env python3
"""
Run fetch_swpc.py every N minutes and keep a rolling log.
Usage:
  python src/daemon_poll.py --interval 5 --runs 100
"""
import time, argparse, subprocess, sys, pathlib, datetime as dt

BASE = pathlib.Path(__file__).resolve().parents[1]
LOG  = BASE/"reports"/"fetch_log.txt"; LOG.parent.mkdir(parents=True, exist_ok=True)

def run_once():
    proc = subprocess.run([sys.executable, str(BASE/"src"/"fetch_swpc.py")],
                          capture_output=True, text=True)
    ts = dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
    LOG.write_text((LOG.read_text() if LOG.exists() else "") + f"[{ts}] {proc.stdout}{proc.stderr}\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=5, help="minutes between fetches")
    ap.add_argument("--runs", type=int, default=0, help="0=run forever; else number of runs")
    args = ap.parse_args()
    i = 0
    while True:
        run_once()
        i += 1
        if args.runs and i >= args.runs: break
        time.sleep(args.interval * 60)
