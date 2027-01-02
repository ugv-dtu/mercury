#!/usr/bin/env python3
"""Find evaluation runs where Nav2 was steering from a frozen robot pose.

Nav2 logs "Failed to make progress" when its own pose moves < 0.3 m for 30 s.
If the EKF trace shows real motion in that same window, Nav2's pose was stale,
so the run says nothing about the lane-memory policy.

Usage: scripts/check_frozen_pose.py [run_final_datas]
"""
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

WINDOW_S = 30.0
MOVED_M = 0.4
BEGIN = re.compile(r'\[(\d+\.\d+)\] \[bt_navigator\]: Begin')
STUCK = re.compile(r'\[(\d+\.\d+)\] \[controller_server\]: Failed to make progress')


def notes(row):
    return dict(p.split('=', 1) for p in row['notes'].split(';') if '=' in p)


def is_frozen(trace_path, log_path, rtf):
    log = log_path.read_text(errors='ignore')
    begin = BEGIN.search(log)
    if not begin:
        return False
    trace = [json.loads(x) for x in trace_path.read_text().splitlines() if x.strip()]
    trace = [a for a in trace if 't' in a and a.get('ekf')]
    for wall in STUCK.findall(log):
        end = (float(wall) - float(begin[1])) * rtf  # wall time -> sim time
        win = [a['ekf'] for a in trace if end - WINDOW_S + 1 <= a['t'] <= end - 1]
        if len(win) >= 5 and max(
                math.hypot(p[0] - win[0][0], p[1] - win[0][1]) for p in win) > MOVED_M:
            return True
    return False


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else 'run_final_datas')
    for path in sorted(root.glob('results_*.csv')):
        table = defaultdict(Counter)
        skipped = 0
        for row in csv.DictReader(path.open()):
            n = notes(row)
            trace = root / 'traces' / n.get('trace', '-')
            log = root / 'logs' / n.get('ep_log', '-')
            if 'invalid' in n or not trace.is_file() or not log.is_file():
                skipped += 1
                continue
            c = table[row['policy'], n.get('ablation', 'none')]
            frozen = is_frozen(trace, log, float(row['real_time_factor'] or 1.0))
            c['runs'] += 1
            c['frozen'] += frozen
            crossed = float(row['crossings']) > 0
            c['cross_all'] += crossed
            if not frozen:
                c['cross_ok'] += crossed
                c['done_ok'] += row['completed'] == '1'
        print(f'\n{path.name} (skipped {skipped} rows without data)')
        print(f"{'policy':<18} {'ablation':<15} {'runs':>4} {'frozen':>6} {'crossed':>7} | not frozen: crossed, reached goal")
        for (pol, abl), c in sorted(table.items()):
            good = c['runs'] - c['frozen']
            print(f"{pol:<18} {abl:<15} {c['runs']:>4} {c['frozen']:>6} {c['cross_all']:>7} | "
                  f"{c['cross_ok']}/{good}, {c['done_ok']}/{good}")


if __name__ == '__main__':
    main()
