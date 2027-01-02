#!/usr/bin/env python3
"""Analyse the evidence-lifetime follow-up as planned in ANALYSIS_PLAN.md. Usage: followup_report.py OUT_DIR"""
import sys

from trap_report import load, ok, pair, wilson

POLICIES = ['fixed_long', 'path_distance', 'evidence_life', 'evidence_influence_life']
TESTS = [('evidence_life', 'fixed_long'), ('evidence_life', 'path_distance'), ('evidence_influence_life', 'evidence_life')]


def scene(seed):
    return f'false, {(3, 10, 30)[(seed // 2) % 3]} frames' if seed % 2 else 'hidden real lane'


runs = load(sys.argv[1])
names = ['hidden real lane', 'false, 3 frames', 'false, 10 frames', 'false, 30 frames']
print('| Policy | ' + ' | '.join(names) + ' | Total (95% CI) | Runs with a crossing |\n|' + '---|' * 7)
for p in POLICIES:
    mine = {s: r for (q, s), r in runs.items() if q == p}
    cells = [[ok(r) for s, r in mine.items() if scene(s) == n] for n in names]
    k, n = sum(map(sum, cells)), len(mine)
    lo, hi = wilson(k, n)
    print(f'| {p} | ' + ' | '.join(f'{sum(c)}/{len(c)}' for c in cells) + f' | {k}/{n} ({lo:.0%} to {hi:.0%}) | '
          f"{sum(int(r['crossings']) > 0 for r in mine.values())} |")
adj = 0.0
for i, (a, b, (n, w, los, pv)) in enumerate(sorted(((a, b, pair(runs, a, b)) for a, b in TESTS), key=lambda t: t[2][3])):
    adj = min(1.0, max(adj, pv * (len(TESTS) - i)))
    print(f'{a} vs {b}: {n} scenes, only first wins {w}, only second wins {los}, p = {pv:.3g}, Holm p = {adj:.3g}')
