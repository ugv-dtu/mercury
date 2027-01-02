#!/usr/bin/env python3
"""Analyse the trap suite exactly as eval_out/night/ANALYSIS_PLAN.md says. Usage: trap_report.py OUT_DIR"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src/simulation'))
from simulation.scenario_gen import generate_trap  # noqa: E402

ORDER = ['fixed', 'fixed_long', 'path_distance', 'prob_no_influence', 'confidence_life', 'influence_life']


def mcnemar(b, c):
    """Exact two-sided p for b wins against c wins."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def wilson(k, n):
    if n == 0:
        return 0.0, 1.0
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n)


def passed(run_dir, seed):
    """True if the robot's base got past the far face of the obstacle (true position, 2 Hz trace)."""
    x, _, lx, _, _ = generate_trap(seed).obs_box
    rows = [json.loads(t) for p in run_dir.glob('traces/*.jsonl') for t in p.read_text().splitlines()]
    return any(r.get('gt') and r['gt'][0] > x + lx / 2 for r in rows)


def load(path):
    """First valid attempt per policy and seed."""
    runs = {}
    for r in sorted(csv.DictReader(Path(path, 'all_attempts.csv').open()), key=lambda r: r['dir']):
        if r['valid'] == '1':
            key = r['policy'], int(r['seed'])
            if key not in runs:
                runs[key] = dict(r, passed=passed(Path(path, r['dir']), key[1]))
    return runs


def ok(r):
    return r['passed'] and int(r['crossings']) == 0


def pair(runs, a, b):
    seeds = [s for p, s in runs if p == a and (b, s) in runs]
    wins = sum(ok(runs[a, s]) and not ok(runs[b, s]) for s in seeds)
    losses = sum(ok(runs[b, s]) and not ok(runs[a, s]) for s in seeds)
    return len(seeds), wins, losses, mcnemar(wins, losses)


def table(runs, title):
    print(f'\n## {title}\n\n| Policy | Scene | Runs | Safe pass (95% CI) | Passed obstacle | Goal reached | Runs with a crossing | Frozen |\n|---|---|---|---|---|---|---|---|')
    cells = defaultdict(list)
    for (p, s), r in runs.items():
        cells[p, 'ghost' if s % 2 else 'trap'].append(r)
    for p in ORDER:
        for scene in ('trap', 'ghost'):
            rs = cells[p, scene]
            if rs:
                k, n = sum(map(ok, rs)), len(rs)
                lo, hi = wilson(k, n)
                print(f"| {p} | {scene} | {n} | {k} = {k / n:.0%} ({lo:.0%} to {hi:.0%}) | {sum(r['passed'] for r in rs)} | {sum(r['completed'] == '1' for r in rs)} "
                      f"| {sum(int(r['crossings']) > 0 for r in rs)} | {sum(r['frozen_local'] == '1' or r['frozen_global'] == '1' for r in rs)} |")


def main():
    runs = load(sys.argv[1])
    table(runs, 'All valid runs')
    n, w, l, p = pair(runs, 'influence_life', 'confidence_life')
    print(f'\nPrimary, influence_life vs confidence_life: {n} seeds, only ours succeeds {w}, only control succeeds {l}, p = {p:.3g}')
    sec = sorted(((b, *pair(runs, 'influence_life', b)) for b in ('path_distance', 'prob_no_influence')), key=lambda x: x[4])
    adj = 0.0
    for i, (b, n, w, l, p) in enumerate(sec):
        adj = min(1.0, max(adj, p * (len(sec) - i)))
        print(f'Secondary, influence_life vs {b}: {n} seeds, wins {w}, losses {l}, p = {p:.3g}, Holm p = {adj:.3g}')
    table({k: r for k, r in runs.items() if r['frozen_local'] != '1' and r['frozen_global'] != '1'}, 'Without frozen runs')


if __name__ == '__main__':
    assert abs(mcnemar(1, 8) - 0.0390625) < 1e-12 and mcnemar(3, 3) == 1.0
    main()
