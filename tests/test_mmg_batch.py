"""Synthetic-only checks. A C++17 compiler is required to run these tests."""
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from waterway_env.mmg_batch import MODES, ReplayBatch, load_kernel


@pytest.fixture(scope='module')
def kernel(tmp_path_factory):
    if not shutil.which('c++'):
        pytest.skip('no native compiler')
    so = tmp_path_factory.mktemp('mmg') / 'kernel.so'
    source = Path(__file__).parents[1] / 'vessels/mmg/kernel.cpp'
    subprocess.run(['c++', '-std=c++17', '-O2', '-shared', '-fPIC',
                    str(source), '-o', str(so)], check=True)
    return load_kernel(so)


def data():
    tr = np.zeros((1, 19, 2, 10), 'f')
    tr[..., 6] = 999
    tr[..., 8:] = [60, 12]
    return dict(tr=tr, vessel=np.array([[5, 90, 14, 4]], 'f'),
                grid=np.full((1, 161, 181), 250, 'uint8'))


@pytest.mark.parametrize('mode', MODES)
def test_causality_and_straight_trim(kernel, mode):
    p = data()
    e = ReplayBatch(p, mode, kernel=kernel)
    x = e.reset([0])
    p['tr'][..., :2] += 10
    p['tr'][:, 1:, :, 2:6] += 100
    np.testing.assert_array_equal(e.reset([0]), x)
    for _ in range(18):
        e.step([1])
    assert e.x[0] == pytest.approx(900)
    assert e.y[0] == pytest.approx(0)
    with pytest.raises(RuntimeError):
        e.step([1])


def test_hidden_contact_and_absorbing_failure(kernel):
    p = data()
    p['tr'][0, 0, 0, 7] = 1
    p['tr'][0, :2, 0, :2] = [[25, -70], [25, 70]]
    e = ReplayBatch(p, kernel=kernel)
    e.reset([0])
    _, _, done = e.step([1])
    assert e.close[0] and done[0] and e.dmin[0] < 0
    assert e.step([1])[1][0] == 0 and e.steps[0] == 1


def test_coupling_and_batch_isolation(kernel):
    p = data()
    r = p['tr'][0]
    r[:, :, 6] = 0
    r[:, 0, 2:6] = [210, 25, -1.5, 0]
    r[:, 1, 2:6] = [65, -20, 2, 0]
    e = ReplayBatch(p, kernel=kernel)
    e.reset([0, 0])
    for _ in range(4):
        e.step([0, 2])
    assert e.y[0] < 0 < e.y[1]
    assert e.stats[:, 5].sum() > 0
    assert np.linalg.norm(e.shift[0] - e.shift[1]) > 0
    assert not p['tr'][..., :2].any()
    e.reset([0])
    assert not e.shift.any()


def test_input_contract(kernel):
    p = data()
    with pytest.raises(ValueError):
        ReplayBatch({**p, 'tr': p['tr'].astype(float)}, kernel=kernel)
    e = ReplayBatch(p, kernel=kernel)
    e.reset([0])
    with pytest.raises(ValueError):
        e.step([-1])


def test_branch_futures_and_hidden_reference(kernel):
    p = data()
    with pytest.raises(ValueError):
        ReplayBatch(p, kind=4, kernel=kernel)
    r = p['tr'][0]
    r[:, 0, 6] = 1001
    r[:, 0, 2] = 50 * np.arange(19)
    r[:, 0, 4] = 5
    r[:, 1, 6] = 0
    r[:, 1, 2:6] = [350, -55, -3, 0]
    e = ReplayBatch(p, kind=4, kernel=kernel)
    obs = e.reset([0])
    c = e.continuations()
    assert c.shape == (1, 6, 3, 8)
    assert c[0, 0, 0, 5] > c[0, 0, 2, 5]
    np.testing.assert_allclose(c[0, 1, :, 4], 1, atol=1e-6)
    np.testing.assert_allclose(e.continuations(True)[0, :, 0], e.continuations(True)[0, :, 2])
    e.step([1])
    np.testing.assert_allclose(e.shift, 0, atol=1e-12)
    r[:, 0, 3] = 100
    r[1:, 1, 2:6] = 0
    np.testing.assert_array_equal(e.reset([0]), obs)
    np.testing.assert_array_equal(e.continuations(), c)
    e.step([1])
    assert np.linalg.norm(e.shift) > 0
    r[0, 0, 7] = 1
    with pytest.raises(ValueError):
        ReplayBatch(p, kind=4, kernel=kernel)


def test_recovery_and_fork(kernel):
    p=data()
    r=p['tr'][0]
    r[:,0,6]=1001
    r[:,1,6]=0
    r[:,1,2:6]=[390,22,-2,0]
    e=ReplayBatch(p, kind=4, kernel=kernel)
    e.reset([0])
    x=e.recovery()
    assert x.shape==(1,6,10) and x[0,1,5]>0
    np.testing.assert_allclose(x[0,1,2],1,atol=1e-6)
    r[1:,:,2:6]=0
    r[:,0,2]=800
    np.testing.assert_array_equal(e.recovery(),x)
    e.step([0])
    z=e.fork([0,0])
    z.step([2,0])
    assert e.i==1 and z.i==2
    assert not np.shares_memory(e.shift,z.shift)
    assert not np.shares_memory(e.q,z.q)
    assert z.h[0]!=z.h[1]
    e.step([2])
    np.testing.assert_array_equal(z.q[0],e.q[0])
    np.testing.assert_array_equal(z.stats[0],e.stats[0])
    np.testing.assert_array_equal(z.shift[0],e.shift[0])
    with pytest.raises(ValueError):
        e.fork([-1])
    e.reset([0,0])
    assert e.fork([1]).progress[0]==0


def test_visible_clearance_uses_current_estimates_only(kernel):
    p = data()
    tr = p['tr'][0]
    tr[:, 0, 6] = 1001
    env = ReplayBatch(p, kind=4, kernel=kernel)
    with pytest.raises(RuntimeError):
        env.visible_clearance()
    env.reset([0, 0])
    np.testing.assert_equal(env.visible_clearance(), [340., 340.])
    tr[0, 1, 2:7] = [133, 0, 1, 0, 30]
    env.shift[1, 1, 0] = 4
    np.testing.assert_allclose(env.visible_clearance(), [58., 62.])
    tr[0, 1, :2] = [1200, 200]
    tr[1:, 1, 2:7] = 0
    tr[0, 0, 2:4] = [1, 0]
    np.testing.assert_allclose(env.visible_clearance(), [58., 62.])
    env.alive[1] = False
    tr[0, 1, 6] = 31
    np.testing.assert_equal(env.visible_clearance(), [340., np.nan])
    np.testing.assert_equal(env.dmin, [500., 500.])


def test_report_envelope_separates_age_and_heading(kernel):
    p = data()
    e = ReplayBatch(p, kind=0, kernel=kernel)
    e.reset([0, 0])
    r = np.zeros((2, 3, 9), 'f')
    r[0, 0] = [130, 60, 0, 0, 30, 90, 12, 0, 1]
    r[0, 1] = [150, 80, 1, 0, 90, 70, 10, 0, 0]
    r[0, 2] = [120, 0, 0, 0, 91, 70, 10, 1, 0]
    z = e.report_envelope(r)
    assert z.shape == (2, 6, 3, 6)
    np.testing.assert_equal(z[1, :, :, :3], 340)
    np.testing.assert_equal(z[0, :, 2, :3], 340)
    np.testing.assert_equal(z[0, 1, :2, 4], [90, 30])
    assert z[0, 1, 1, 1] <= z[0, 1, 1, 0] < z[0, 1, 1, 2]
    np.testing.assert_equal(z[0, :, 0, 0], z[0, :, 0, 2])
    p['tr'][:, :, :, :6] = 15
    np.testing.assert_equal(z, e.report_envelope(r))
    e.alive[0] = False
    assert np.isnan(e.report_envelope(r)[0]).all()
    with pytest.raises(ValueError):
        e.report_envelope(r[1:])
    r[0, 0, 4] = -1
    with pytest.raises(ValueError):
        e.report_envelope(r)
