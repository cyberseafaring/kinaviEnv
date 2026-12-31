"""Select targets by the extra maneuver conflicts each target represents."""

import numpy as np

TIMES = np.arange(10., 121., 10.)
KNOT = 1852 / 3600


def branches(xy, speed, heading):
    """14 kinematic probes, with course and speed ramping for 30 s."""
    ramp = np.minimum((TIMES - 5) / 30, 1)
    delta = np.tile(np.arange(-45, 46, 15), 2)
    factor = np.repeat([1., .6], 7)
    h = np.deg2rad(heading + delta[:, None] * ramp)
    v = speed * (1 + (factor[:, None] - 1) * ramp)
    steps = np.stack([v * np.sin(h), v * np.cos(h)], axis=-1) * 10
    return xy + np.cumsum(np.pad(steps, ((0, 0), (1, 0), (0, 0))), axis=1)


def clearance(paths, tracks):
    """Minimum sampled distance per target and branch, excluding time zero."""
    diff = tracks[:, None] - paths[None, :, 1:]
    return np.sqrt(np.einsum("...i,...i->...", diff, diff).min(axis=2))


def select_indices(distance, predicted, allowed, k, *, marginal=True):
    """Greedy max coverage. Ties favor nearer targets, then input order."""
    score = np.clip(1 - predicted[:, allowed] / 300., 0, 1)
    covered = np.zeros(score.shape[1])
    selected = []
    for _ in range(min(k, len(distance))):
        gains = np.maximum(score - covered, 0).sum(axis=1)
        gains[selected] = -1
        best = int(np.lexsort((distance, -gains))[0])
        selected.append(best)
        if marginal:
            covered = np.maximum(covered, score[best])
    return selected


def closest_indices(distance, predicted, allowed, k):
    """Rank vessels by the closest approach across all chart-clear probes."""
    if not allowed.any():
        return np.argsort(distance, kind="stable")[:k]
    return np.lexsort((distance, predicted[:, allowed].min(axis=1)))[:k]


def choose_targets(ego, targets, chart, k, method="coverage"):
    if len(targets) <= k:
        return targets
    origin = np.array([ego.position.x, ego.position.y])
    paths = branches(origin, ego.speed, ego.heading)
    pos = np.array([[t.position.x, t.position.y] for t in targets])
    vel = np.array([[t.velocity.vx, t.velocity.vy] for t in targets])
    forecast = pos[:, None] + vel[:, None] * TIMES[None, :, None]
    selector = closest_indices if method == "closest" else select_indices
    idx = selector(np.linalg.norm(pos - origin, axis=1),
                   clearance(paths, forecast), chart.admissible(paths), k)
    return [targets[i] for i in idx]
