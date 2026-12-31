"""Convert irregular, locally projected AIS reports to ReplayBatch track arrays."""
import numpy as np

TIMES = np.arange(0, 181, 10)


def align_track(times, pos, vel, max_age=30, max_gap=90):
    """Return (19,7) records and an independent (18,) scoring mask.

    times in seconds relative to start. pos and vel in local x-forward,
    y-starboard metres and m/s. Supply distinct ordered timestamps, including
    available reports up to max_gap before and after the episode.
    """
    ts = np.asarray(times, dtype=float)
    pos, vel = np.asarray(pos, dtype=float), np.asarray(vel, dtype=float)
    if (ts.ndim != 1 or not ts.size or not np.all(np.diff(ts) > 0)
            or pos.shape != (len(ts), 2) or vel.shape != pos.shape
            or not all(np.isfinite(a).all() for a in (ts, pos, vel))):
        raise ValueError('expected finite, strictly ordered reports with 2D positions and velocities')
    idx = ts.searchsorted(TIMES, side='right') - 1
    age = TIMES - ts[idx]
    asof = pos[idx] + age[:, None] * vel[idx]
    unseen = (idx < 0) | (age > max_age)
    age[unseen] = 999
    asof[unseen] = 1e5
    velocity = vel[idx].copy()
    velocity[unseen] = 0
    truth = np.column_stack([np.interp(TIMES, ts, s) for s in pos.T])
    good = ((idx[:-1] >= 0) & (TIMES[1:] <= ts[-1])
            & (np.linalg.norm(np.diff(truth, axis=0), axis=1) <= 150))
    for j in np.flatnonzero(np.diff(ts) > max_gap):
        good &= (TIMES[:-1] >= ts[j+1]) | (TIMES[1:] <= ts[j])
    return np.column_stack((truth, asof, velocity, age)).astype('f'), good


def chart_margin(valid):
    """Distance to excluded grid centres, with one invalid pixel outside all edges."""
    from scipy.ndimage import distance_transform_edt
    if valid.shape != (161, 181) or valid.dtype != bool:
        raise ValueError('expected a 161 x 181 boolean chart mask')
    distance = distance_transform_edt(np.pad(valid, 1))[1:-1, 1:-1]
    return (distance * 10).clip(0, 250).astype('uint8')
