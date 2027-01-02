"""Deterministic random-scenario generator with fixed-in-advance ranges for fair evaluation.

Debug seeds (0..4) and final evaluation seeds (100..109) are strictly disjoint.
Includes neutral cases where lane memory is NOT needed (no occlusion, wide lane, no obstacle).
"""

from dataclasses import dataclass, replace
import math
import random
from typing import Optional, Tuple

DEBUG_SEEDS = range(0, 5)
FINAL_SEEDS = range(100, 110)

# Fixed-in-advance parameter ranges (asphalt corridor y in [-2.51, +2.48] m on straight x in [0, 8])
RANGES = {
    'goal_x_m': (6.0, 7.5),
    'obs_x_m': (2.8, 4.2),
    'obs_len_x_m': (0.6, 1.0),
    'obs_gap_m': (1.05, 2.20),       # gap between right edge of obs and asphalt right edge (-2.51 m)
    'occlude_start_x_m': (1.0, 2.0),
    'occlude_len_m': (1.2, 3.2),     # kept < max_blind_stop_dist_m (4.0 m)
    'clutter_count': (0, 32),        # 0 = clean, 32 = exceeds K_max=30 budget
    'p_no_occlusion': 0.25,          # cases where memory is not needed
    'p_no_obstacle': 0.25,           # cases where wide lane leaves obstacle-free corridor
}

RIGHT_EDGE_Y = -2.51
LEFT_EDGE_Y = 2.48


@dataclass(frozen=True)
class RandomScenario:
    seed: int
    split: str                       # 'debug' | 'final' | 'custom'
    start: Tuple[float, float, float]
    goal: Tuple[float, float]
    obs_box: Optional[Tuple[float, float, float, float, float]]  # (x, y, lx, ly, lz)
    occlude_side: str                # 'none' | 'right' | 'left'
    occlude_start_x: float
    occlude_len_m: float
    clutter_count: int
    memory_needed_expected: bool
    ghost_x: float = 0.0             # > 0: false line across the right side at this x
    ghost_frames: int = 3            # number of frames the false line is seen
    ghost_kind: str = ''             # '' | one of GHOST_KINDS
    ghost_lines: Tuple[Tuple[float, float, float, float], ...] = ()
    hidden_sec: float = 0.0          # > 0: the hidden area opens again after this time


TRAP_SEED_BASE = 1000


def generate_trap(seed: int) -> RandomScenario:
    """Hidden-lane detour: the short way round the obstacle crosses the hidden right lane edge.

    Even seeds are 'trap' (real lane hidden). Odd seeds are 'ghost': the same kind of scene, mirrored in
    difficulty, where the right side is free and a false line across it was seen just before it was hidden.
    Ranges were fixed before any policy comparison was run.
    """
    rng = random.Random(30_000 + int(seed))
    ghost = bool(int(seed) % 2)
    obs_x = round(rng.uniform(2.8, 4.4), 3)
    obs_lx = round(rng.uniform(0.6, 1.0), 3)
    if ghost:
        gap_right, gap_left = rng.uniform(1.9, 2.3), rng.uniform(-0.3, -0.1)
    else:
        gap_right, gap_left = rng.uniform(0.15, 0.45), rng.uniform(1.9, 2.3)
    y0, y1 = RIGHT_EDGE_Y + gap_right, LEFT_EDGE_Y - gap_left
    start_y = round(rng.uniform(-1.5, -0.9), 3)
    occ_start = round(rng.uniform(0.3, 0.8), 3)
    occ_len = round(obs_x + 0.5 * obs_lx + 1.0 - occ_start, 3)
    return RandomScenario(
        seed=int(seed), split='custom', start=(0.0, start_y, 0.0),
        goal=(round(obs_x + 2.6, 3), round(rng.uniform(-1.5, -0.9), 3)),
        obs_box=(obs_x, round(0.5 * (y0 + y1), 3), obs_lx, round(y1 - y0, 3), 0.6),
        occlude_side='right', occlude_start_x=occ_start, occlude_len_m=occ_len,
        clutter_count=0, memory_needed_expected=not ghost,
        ghost_x=round(obs_x - 0.5 * obs_lx - rng.uniform(0.3, 0.8), 3) if ghost else 0.0,
        # Seeds from 3000: false lines seen for longer too, so that a rule trusting long sightings can lose.
        ghost_frames=(3, 10, 30)[(int(seed) // 2) % 3] if int(seed) >= 3000 else 3,
    )


GHOST_KINDS = ('across', 'diagonal', 'parallel', 'bend', 'fragments')


def _pieces(x: float, y: float, angle: float, length: float):
    """One straight line cut into 0.25 m pieces, the length the lane detector sends."""
    c, s = 0.25 * math.cos(angle), 0.25 * math.sin(angle)
    return [(x + k * c, y + k * s, x + (k + 1) * c, y + (k + 1) * s) for k in range(int(round(length / 0.25)))]


def generate_mix(seed: int) -> RandomScenario:
    """Trap scenes with five shapes of false line, and a view that opens again in half of the scenes.

    Even seeds hide a real lane, odd seeds show a false one. Every 60 seeds cover each false-line shape,
    3, 10 or 30 frames, and both view types equally often.
    """
    base = generate_trap(seed)
    rng = random.Random(50_000 + int(seed))
    k = int(seed) // 2
    hidden_sec = round(rng.uniform(10.0, 35.0), 1) if k % 2 else 0.0
    if not int(seed) % 2:
        return replace(base, hidden_sec=hidden_sec)
    kind, gx = GHOST_KINDS[(k // 2) % 5], base.ghost_x
    if kind == 'across':
        lines = _pieces(gx, -2.45, 0.5 * math.pi, 2.0)
    elif kind == 'diagonal':
        lines = _pieces(gx - 0.8, -2.45, math.radians(rng.uniform(40.0, 60.0)), 2.5)
    elif kind == 'parallel':
        lines = _pieces(gx - 1.2, RIGHT_EDGE_Y + rng.uniform(0.7, 1.3), math.radians(rng.uniform(-5.0, 5.0)), 2.5)
    elif kind == 'bend':
        # Leaves the real lane line and turns into the road: the hardest one to tell from a real bend.
        lines = _pieces(gx - 1.5, RIGHT_EDGE_Y, math.radians(rng.uniform(25.0, 40.0)), 3.0)
    else:
        lines = [p for _ in range(5) for p in _pieces(gx + rng.uniform(-0.7, 0.7), rng.uniform(-2.3, -0.6),
                                                      rng.uniform(-1.5, 1.5), 0.25)]
    return replace(base, hidden_sec=hidden_sec, ghost_kind=kind, ghost_frames=(3, 10, 30)[(k // 10) % 3],
                   ghost_lines=tuple(tuple(round(v, 3) for v in p) for p in lines))


def classify_seed(seed: int) -> str:
    if seed in DEBUG_SEEDS:
        return 'debug'
    if seed in FINAL_SEEDS:
        return 'final'
    return 'custom'


def generate_scenario(seed: int, allow_final: bool = False) -> RandomScenario:
    """Generate a reproducible scenario from a seed; blocks accidental final-seed use in debug."""
    split = classify_seed(int(seed))
    if split == 'final' and not allow_final:
        raise ValueError(
            f'Seed {seed} is reserved for FINAL evaluation (100..109). '
            'Pass allow_final=True only after evaluation_protocol.md is approved.'
        )

    rng = random.Random(10_000 + int(seed))
    goal_x = round(rng.uniform(*RANGES['goal_x_m']), 3)
    start_y = round(rng.uniform(-1.3, 0.3), 3)
    goal_y = round(rng.uniform(-1.5, -0.2), 3)

    no_obs = rng.random() < RANGES['p_no_obstacle']
    obs_box: Optional[Tuple[float, float, float, float, float]] = None
    gap_m = LEFT_EDGE_Y - RIGHT_EDGE_Y
    if not no_obs:
        obs_x = round(rng.uniform(*RANGES['obs_x_m']), 3)
        obs_lx = round(rng.uniform(*RANGES['obs_len_x_m']), 3)
        gap_m = round(rng.uniform(*RANGES['obs_gap_m']), 3)
        obs_ymin = RIGHT_EDGE_Y + gap_m
        obs_ymax = LEFT_EDGE_Y + 0.30
        obs_ly = round(obs_ymax - obs_ymin, 3)
        obs_yc = round(0.5 * (obs_ymin + obs_ymax), 3)
        obs_box = (obs_x, obs_yc, obs_lx, obs_ly, 0.6)

    no_occ = rng.random() < RANGES['p_no_occlusion']
    if no_occ:
        occlude_side = 'none'
        occ_start = 0.0
        occ_len = 0.0
    else:
        occlude_side = 'right'
        occ_start = round(rng.uniform(*RANGES['occlude_start_x_m']), 3)
        occ_len = round(rng.uniform(*RANGES['occlude_len_m']), 3)

    clutter_choices = (0, 0, 16, 32)
    clutter_count = rng.choice(clutter_choices)
    # Heuristic tag only (never fed to the robot policy!)
    memory_needed = (occlude_side != 'none') and (not no_obs) and (gap_m <= 1.50)

    return RandomScenario(
        seed=int(seed),
        split=split,
        start=(0.0, start_y, 0.0),
        goal=(goal_x, goal_y),
        obs_box=obs_box,
        occlude_side=occlude_side,
        occlude_start_x=occ_start,
        occlude_len_m=occ_len,
        clutter_count=clutter_count,
        memory_needed_expected=memory_needed,
    )
