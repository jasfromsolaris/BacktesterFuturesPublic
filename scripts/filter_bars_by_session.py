#!/usr/bin/env python3
"""
Create a session-filtered copy of a bar file (e.g. MNQ.txt → MNQ_NY.txt).
Keeps only bars in [start_hour, end_hour) in the file's timezone (e.g. CT for CME).
Use for faster optimization when you only trade NY session.

Example (NY session + 1h warmup, data in Central Time):
  python filter_bars_by_session.py data/MNQ.txt data/MNQ_NY.txt --start 7 --end 16

Usage:
  python filter_bars_by_session.py <input.txt> <output.txt> [--start HOUR] [--end HOUR]
  Hours are 0-23. End is exclusive (e.g. 7-16 keeps 7:00 through 15:59).
"""
import argparse
from datetime import datetime


def main():
    ap = argparse.ArgumentParser(description="Filter bar file by session hours")
    ap.add_argument("input", help="Input bar file (YYYYMMDD HHMMSS;O;H;L;C;V)")
    ap.add_argument("output", help="Output bar file")
    ap.add_argument("--start", type=int, default=7, help="Start hour (inclusive), 0-23")
    ap.add_argument("--end", type=int, default=16, help="End hour (exclusive), 0-23")
    args = ap.parse_args()

    if not (0 <= args.start <= 23 and 0 <= args.end <= 23):
        print("Hours must be 0-23")
        return 1

    kept = 0
    total = 0
    with open(args.input, "r", encoding="utf-8") as fin, open(args.output, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            parts = line.split(";")
            if len(parts) < 6:
                continue
            try:
                dt = datetime.strptime(parts[0], "%Y%m%d %H%M%S")
                total += 1
                if args.start < args.end:
                    if args.start <= dt.hour < args.end:
                        fout.write(line + "\n")
                        kept += 1
                else:
                    # Overnight range e.g. 22-6
                    if dt.hour >= args.start or dt.hour < args.end:
                        fout.write(line + "\n")
                        kept += 1
            except ValueError:
                continue

    print(f"Kept {kept:,} of {total:,} bars (hours {args.start}-{args.end}) → {args.output}")
    return 0


if __name__ == "__main__":
    exit(main())
