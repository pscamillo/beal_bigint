#!/usr/bin/env python3
"""
coverage_ledger.py — manage results/coverage_ledger.csv for Frente B.

The CSV is appended directly by the binary via --ledger flag. This script
provides query helpers (status, check, list_completed) for the shell wrappers.

Usage:
    python3 coverage_ledger.py status
    python3 coverage_ledger.py check <bound> <expmin> <expmax> <mode>
    python3 coverage_ledger.py list_completed
"""

import csv
import sys
from pathlib import Path

LEDGER_PATH = "results/coverage_ledger.csv"
COLUMNS = [
    "bound", "expmin", "expmax", "c_min", "c_max", "mode", "verify_mode",
    "wall_seconds", "candidates", "confirmed", "unique_hits",
    "fps", "coprime_hits", "date", "gpu", "result_file", "notes",
]


def read_ledger():
    if not Path(LEDGER_PATH).exists():
        return []
    with open(LEDGER_PATH, "r", newline="") as f:
        return list(csv.DictReader(f))


def cmd_status():
    rows = read_ledger()
    if not rows:
        print("No runs in ledger yet.")
        return 0
    print(f"Total runs: {len(rows)}")
    total_wall = sum(float(r.get("wall_seconds", 0) or 0) for r in rows)
    total_hits = sum(int(r.get("unique_hits", 0) or 0) for r in rows)
    total_coprime = sum(int(r.get("coprime_hits", 0) or 0) for r in rows)
    total_fps = sum(int(r.get("fps", 0) or 0) for r in rows)
    print(f"  cumulative wall_seconds: {total_wall:.1f}")
    print(f"  cumulative unique hits:  {total_hits}")
    print(f"  cumulative FPs:          {total_fps}")
    print(f"  cumulative coprime hits: {total_coprime}")
    if total_coprime > 0:
        print("  ⚠️  Coprime hits found — investigate result files!")
    print()
    print(f"{'bound':>7} {'exp':>6} {'mode':>9} {'verify':>10} "
          f"{'wall_s':>8} {'hits':>7} {'fps':>5} {'coprime':>7}  date")
    for r in rows:
        print(f"{r['bound']:>7} {r['expmin']:>2}-{r['expmax']:<3} "
              f"{r['mode']:>9} {r['verify_mode']:>10} "
              f"{float(r.get('wall_seconds', 0) or 0):>8.1f} "
              f"{r.get('unique_hits', 0):>7} {r.get('fps', 0):>5} "
              f"{r.get('coprime_hits', 0):>7}  {r.get('date', '')}")
    return 0


def cmd_check(args):
    if len(args) < 4:
        print("Usage: check <bound> <expmin> <expmax> <mode>", file=sys.stderr)
        return 1
    bound, expmin, expmax, mode = args[:4]
    rows = read_ledger()
    for r in rows:
        if (r["bound"] == bound and r["expmin"] == expmin
                and r["expmax"] == expmax and r["mode"] == mode):
            return 0  # found
    return 1


def cmd_list_completed():
    rows = read_ledger()
    seen = set()
    for r in rows:
        key = (r["bound"], r["expmin"], r["expmax"], r["mode"])
        seen.add(key)
    for k in sorted(seen, key=lambda x: (int(x[0]), int(x[1]), int(x[2]), x[3])):
        print(f"bound={k[0]} exp={k[1]}-{k[2]} mode={k[3]}")
    return 0


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    cmd = sys.argv[1]
    args = sys.argv[2:]
    if   cmd == "status":         return cmd_status()
    elif cmd == "check":          return cmd_check(args)
    elif cmd == "list_completed": return cmd_list_completed()
    else:
        print(f"Unknown command: {cmd}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
