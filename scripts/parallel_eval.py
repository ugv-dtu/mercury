#!/usr/bin/env python3
"""Run evaluation episodes in parallel containers without overloading the computer.

Every episode gets its own container, ROS domain and Gazebo partition. An episode only counts if its
real-time factor is >= 0.9 and it missed < 1% of deadlines; otherwise it is rerun (at most 2 times).
No new episode starts while free memory is low. Re-running the same command resumes.

Example: scripts/parallel_eval.py eval_out/night/smoke --scenarios T1,T2B,T10 --seeds 0 --slots 6
"""
import argparse
import csv
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rmw_report import frozen  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
MIN_FREE_MB, KILL_FREE_MB = 2200, 900
INNER = '''(sleep 12; exec python3 scripts/pose_probe.py "$1/probe.jsonl") & p=$!
d="$1"; shift; ros2 run simulation eval_harness --fresh-sim --ep-log-dir "$d/logs" --trace-dir "$d/traces" \
--sim-log "$d/sim.log" --out "$d/result.csv" "$@"; rc=$?; kill $p 2>/dev/null; exit $rc'''


def free_mb():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable'):
            return int(line.split()[1]) // 1024


def seeds(text):
    a, _, b = text.partition('..')
    return list(range(int(a), int(b) + 1)) if b else [int(x) for x in text.split(',')]


def read(job, d):
    """Parse one finished attempt into a row, with freeze and validity flags."""
    try:
        r = list(csv.DictReader((d / 'result.csv').open()))[-1]
    except (OSError, IndexError):
        r = {'notes': 'crash=no_result'}
    probe = []
    if (d / 'probe.jsonl').is_file():
        probe = [json.loads(x) for x in (d / 'probe.jsonl').read_text().splitlines() if x.endswith('}')]
    r.update(job, dir=d.name)
    r['gpu'] = (d / 'gpu').read_text() if (d / 'gpu').is_file() else ''
    r['probe_ok'] = int(any(x.get('local') and x.get('ekf') for x in probe))
    r['frozen_local'], r['frozen_global'] = (int(frozen(probe, n)) for n in ('local', 'global'))
    r['valid'] = int('invalid=1' not in r['notes'] and 'crash=' not in r['notes']
                     and float(r.get('real_time_factor') or 0) >= 0.9
                     and float(r.get('missed_deadlines_pct') or 99) < 1.0)
    return r


def write(out, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (out / 'all_attempts.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r['dir']))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path)
    ap.add_argument('--policies', default='fixed,fixed_long,path_distance,prob_no_influence,prob_kl_now,prob_kl_future')
    ap.add_argument('--scenarios', default='T1,T2B,T10')
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--rmw', default='rmw_fastrtps_cpp')
    ap.add_argument('--ablation', default='none')
    ap.add_argument('--random-suite', action='store_true')
    ap.add_argument('--trap-suite', action='store_true')
    ap.add_argument('--mix-suite', action='store_true')
    ap.add_argument('--slots', type=int, default=6)
    ap.add_argument('--base-slot', type=int, default=1)
    ap.add_argument('--gpus', default='nvidia,dri', help='GPUs to share the slots between (dri = Intel/AMD)')
    a = ap.parse_args()
    gpus = a.gpus.split(',')
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in seeds(a.seeds):
        for sc in (['R'] if a.random_suite else ['M'] if a.mix_suite else ['H'] if a.trap_suite else a.scenarios.split(',')):
            block = [dict(rmw=m, policy=p, scenario=sc, seed=s, ablation=b)
                     for m in a.rmw.split(',') for p in a.policies.split(',') for b in a.ablation.split(',')]
            random.Random(f'{s}{sc}').shuffle(block)  # balanced: every variant of a case runs close together
            jobs += block
    rows, queue = [], []
    for j in jobs:
        j['id'] = '_'.join(str(j[k]) for k in ('rmw', 'policy', 'scenario', 'seed', 'ablation'))
        past = [read(j, d) for d in sorted(a.out.glob(f"{j['id']}.a[0-9]")) if (d / 'done').exists()]
        rows += past
        if not any(r['valid'] for r in past) and len(past) < 3:
            queue.append((j, len(past) + 1))
    total, running, last, t0 = len(queue), {}, 0.0, time.time()
    print(f'{total} episodes to run, {a.slots} slots, {free_mb()} MB free', flush=True)

    def stop(*_):
        for p, *_r in running.values():
            os.killpg(p.pid, signal.SIGTERM)
        sys.exit(1)
    signal.signal(signal.SIGTERM, stop)

    while queue or running:
        for slot, (p, j, n, d, t) in list(running.items()):
            if p.poll() is None and time.time() - t < 420:
                continue
            if p.poll() is None:
                subprocess.run(['docker', 'kill', f'mercury_{slot}_{p.pid}'], capture_output=True)
                p.wait()
            (d / 'done').touch()
            r = read(j, d)
            rows.append(r)
            write(a.out, rows)
            del running[slot]
            if not r['valid'] and n < 3:
                queue.append((j, n + 1))
            print(f"{time.strftime('%T')} {d.name} valid={r['valid']} done={r.get('completed')} cross={r.get('crossings')} "
                  f"rtf={r.get('real_time_factor')} miss={r.get('missed_deadlines_pct')} "
                  f"frozen={r['frozen_local']}{r['frozen_global']} probe={r['probe_ok']} left={len(queue) + len(running)} free={free_mb()}MB", flush=True)
        if free_mb() < KILL_FREE_MB and running:
            slot = max(running, key=lambda k: running[k][4])
            print(f'LOW MEMORY {free_mb()} MB: stopping the newest run', flush=True)
            subprocess.run(['docker', 'kill', f'mercury_{slot}_{running[slot][0].pid}'], capture_output=True)
            time.sleep(5)
        slot = next((k for k in range(a.base_slot, a.base_slot + a.slots) if k not in running), None)
        if queue and slot and free_mb() > MIN_FREE_MB and time.time() - last > 5:
            j, n = queue.pop(0)
            d = a.out / f"{j['id']}.a{n}"
            subprocess.run(['rm', '-rf', str(d)])  # only an unfinished attempt of this exact episode
            d.mkdir()
            gpu = gpus[slot % len(gpus)]
            (d / 'gpu').write_text(gpu)
            rel = os.path.relpath(d.resolve(), REPO)
            what = ['--random-suite'] if a.random_suite else ['--mix-suite'] if a.mix_suite else ['--trap-suite'] if a.trap_suite else ['--scenarios', j['scenario']]
            p = subprocess.Popen(
                ['docker/sim.sh', 'run', 'bash', '-c', INNER, '_', rel, '--policies', j['policy'], *what,
                 '--seeds', str(j['seed']), '--ablation', j['ablation']],
                cwd=REPO, env={**os.environ, 'SLOT': str(slot), 'RMW': j['rmw'], 'GPU': gpu}, start_new_session=True,
                stdin=subprocess.DEVNULL, stdout=(d / 'console').open('w'), stderr=subprocess.STDOUT)
            running[slot], last = (p, j, n, d, time.time()), time.time()
        time.sleep(1)
    good = sum(r['valid'] for r in rows)
    print(f'FINISHED {good} valid of {len(rows)} attempts in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
