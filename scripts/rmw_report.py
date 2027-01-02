#!/usr/bin/env python3
"""Count frozen Nav2 poses per middleware. Usage: rmw_report.py OUT_DIR"""
import csv
import json
import math
import sys
from math import comb
from pathlib import Path

LAG_S, GAP_M = 2.0, 0.4


def frozen(rows, name):
    """Longest time footprints kept arriving while far from the EKF pose."""
    start = worst = None
    for prev, r in zip(rows, rows[1:]):
        a, b, e = prev.get(name), r.get(name), r.get('ekf')
        bad = a and b and e and b[3] > a[3] and math.hypot(b[1] - e[1], b[2] - e[2]) > GAP_M
        if bad:
            start = start if start is not None else e[0]
            worst = max(worst or 0, e[0] - start)
        elif b and a and b[3] > a[3]:
            start = None
    return worst is not None and worst >= LAG_S


def fisher(a, n, c, m):
    """Two-sided Fisher exact test for a/n against c/m."""
    k, tot = a + c, comb(n + m, a + c)
    p = {i: comb(n, i) * comb(m, k - i) / tot for i in range(max(0, k - m), min(n, k) + 1)}
    return sum(v for v in p.values() if v <= p[a] * (1 + 1e-9))


def main():
    res = {}
    for d in sorted(Path(sys.argv[1]).glob('rmw_*')):
        table = {}
        if (d / 'results_rmw.csv').is_file():
            for r in csv.DictReader((d / 'results_rmw.csv').open()):
                if 'invalid=1' not in r['notes']:
                    table[f"{r['scenario']}_s{r['seed']}"] = r
        bad, used, done, slow = [], 0, 0, 0
        for run, r in table.items():
            f = d / 'probe' / f'{run}.jsonl'
            rows = [json.loads(x) for x in f.read_text().splitlines() if x.endswith('}')] if f.is_file() else []
            if not any(x.get('local') and x.get('ekf') for x in rows):
                print(f'{d.name} {run}: no probe data, not counted')
                continue
            used += 1
            done += r['completed'] == '1'
            slow += float(r['real_time_factor'] or 0) < 0.9
            hit = [n for n in ('local', 'global') if frozen(rows, n)]
            if hit:
                bad.append(f"{run}({'+'.join(hit)})")
        res[d.name] = (len(bad), used)
        print(f"{d.name}: frozen {len(bad)}/{used}, reached goal {done}/{used}, real-time factor below 0.9: {slow}  {' '.join(bad)}")
    if len(res) == 2 and all(n for _, n in res.values()):
        (a, n), (c, m) = res.values()
        print(f'Fisher exact p = {fisher(a, n, c, m):.3f}')


if __name__ == '__main__':
    main()
