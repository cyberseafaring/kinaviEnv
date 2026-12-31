"""Pure synthetic tests for discrete batch replay."""
import numpy as np
import pytest

from waterway_env.enc_replay import MODES, ReplayBatch
from waterway_env.tools.enc_replay_pack import align_track, chart_margin


def pack():
    tr = np.zeros((1, 19, 3, 7), 'f')
    tr[..., 0] = tr[..., 2] = [150, 250, 300]
    tr[..., 1] = tr[..., 3] = [-200, 200, 50]
    return dict(tr=tr, grid=np.full((1, 161, 181), 250, 'uint8'),
                speed=np.array([5.], 'f'), index=np.array([0]))


@pytest.mark.parametrize('mode', MODES)
def test_policy_never_reads_truth_or_future(mode):
    data = pack()
    env = ReplayBatch(data, mode)
    a = env.reset([0])
    data['tr'][:, :, :, :2] += 150
    data['tr'][:, 1:, :, 2:] += 15
    np.testing.assert_array_equal(a, env.reset([0]))
    assert np.isfinite(a).all()
    assert env.step([1])[0].shape == a.shape


def test_invisible_track_crossing_between_samples_and_absorption():
    p = pack()
    p['tr'][0, :, 2, 6] = 999
    p['tr'][0, :2, 2, :2] = [[25, -70], [25, 70]]
    e = ReplayBatch(p, 'pair')
    e.reset([0])
    _, reward, done = e.step([1])
    assert done[0] and reward[0] < 0 and e.dmin[0] == 0
    assert e.step([1])[1][0] == 0 and e.steps[0] == 1
    p['supported'] = np.ones((1, 18, 3), bool)
    p['supported'][0, 0, 2] = False
    e.reset([0])
    assert not e.step([1])[2][0]


def test_grid_crossing_and_horizon():
    p = pack()
    valid = np.ones((161, 181), bool)
    valid[80, 23] = False
    p['grid'][0] = chart_margin(valid)
    e = ReplayBatch(p)
    e.reset([0])
    assert e.step([1])[2][0] and e.bank[0]
    p['grid'][:] = 250
    p['tr'][..., 1] += 1000
    e.reset([0])
    for _ in range(18):
        e.step([1])
    assert e.x[0] == 900 and e.success[0]
    with pytest.raises(RuntimeError):
        e.step([1])


def test_late_arrival_and_long_gap():
    tr, ok = align_track([10, 20, 120], [[0, 0], [50, 0], [550, 0]], [[5, 0]]*3)
    assert tr[0, 6] == 999 and tr[0, 4] == 0
    assert tr[5, 2] == 200 and tr[6, 6] == 999
    assert np.flatnonzero(ok).tolist() == [1]


def test_action_order_ablation_preserves_values():
    p = pack()
    risks = ReplayBatch(p, 'pair').reset([0])[0, 12:].reshape(2, 6)
    ordered = ReplayBatch(p, 'sorted').reset([0])[0, 12:].reshape(2, 6)
    np.testing.assert_allclose(np.sort(risks, axis=1), np.sort(ordered, axis=1))
    assert not np.allclose(risks, ordered)
