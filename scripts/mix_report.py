#!/usr/bin/env python3
"""Report the mixed scenes (generate_mix). Usage: mix_report.py OUT_DIR [POLICY_A:POLICY_B ...]"""
import json
import statistics
import sys
from pathlib import Path

from trap_report import load, ok, pair, wilson

from simulation.scenario_gen import GHOST_KINDS, generate_mix


def trace(path, r):
    return [json.loads(t) for p in Path(path, r['dir']).glob('traces/*.jsonl') for t in p.read_text().splitlines()]


def pass_time(path, r):
    x, _, lx, _, _ = generate_mix(int(r['seed'])).obs_box
    return next((q['t'] for q in trace(path, r) if q.get('gt') and q['gt'][0] > x + lx / 2), None)


def main():
    path = sys.argv[1]
    runs = load(path)
    common = set.intersection(*({s for q, s in runs if q == p} for p in {p for p, _ in runs}))
    print(f'{len(runs)} valid runs, {len(common)} scenes valid for every policy. Only those scenes are in the table.\n')
    groups = [('Hidden lane, stays hidden', lambda s: not s.ghost_kind and not s.hidden_sec),
              ('Hidden lane, view reopens', lambda s: not s.ghost_kind and s.hidden_sec),
              ('False, stays hidden', lambda s: s.ghost_kind and not s.hidden_sec),
              ('False, view reopens', lambda s: s.ghost_kind and s.hidden_sec)]
    groups += [(k, lambda s, k=k: s.ghost_kind == k) for k in GHOST_KINDS]
    groups += [(f'{n} frames', lambda s, n=n: s.ghost_kind and s.ghost_frames == n) for n in (3, 10, 30)]
    print('| Policy | Total (95% CI) | ' + ' | '.join(g for g, _ in groups) + ' | Crossed | Reached goal | Median s to pass |')
    print('|' + '---|' * (len(groups) + 5))
    lines = []
    for p in {p for p, _ in runs}:
        mine = {s: runs[p, s] for s in common}
        k, n = sum(map(ok, mine.values())), len(mine)
        lo, hi = wilson(k, n)
        cells = []
        for _, want in groups:
            c = [ok(r) for s, r in mine.items() if want(generate_mix(s))]
            cells.append(f'{sum(c)}/{len(c)}')
        ts = [t for t in (pass_time(path, r) for r in mine.values() if ok(r)) if t]
        lines.append((k, f"| {p} | {k}/{n} ({lo:.0%} to {hi:.0%}) | " + ' | '.join(cells)
                      + f" | {sum(int(r['crossings']) > 0 for r in mine.values())} | {sum(r['completed'] == '1' for r in mine.values())}"
                      + f" | {statistics.median(ts) if ts else 0:.0f} |"))
    print('\n'.join(t for _, t in sorted(lines, reverse=True)))
    for a, b in (x.split(':') for x in sys.argv[2:]):
        n, w, los, pv = pair(runs, a, b)
        print(f'\n{a} vs {b}: {n} scenes, only first wins {w}, only second wins {los}, p = {pv:.3g}')


if __name__ == '__main__':
    main()
