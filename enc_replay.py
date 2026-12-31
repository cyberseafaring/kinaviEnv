"""Batched 180 s chart-constrained replay for discrete-control experiments.

Local axes in metres: x follows the initial course, y points to starboard.
Historical contacts are exogenous. Training and evaluation score all tracks
in the fixed, interpolation-supported roster, including stale contacts.
"""
import numpy as np

HEADING = np.deg2rad(np.array([-25, 0, 25] * 2, dtype='f'))
POWER = np.array([1, 1, 1, .6, .6, .6], dtype='f')
MODES = ('near', 'cpa', 'closest', 'pair', 'fleet', 'early', 'nochart', 'merged', 'late', 'set', 'sorted', 'identity')


def load_pack(path):
    with np.load(path, allow_pickle=False) as data:
        keys = ['tr', 'grid', 'speed', 'index']
        if 'supported' in data:
            keys.append('supported')
        return {k: data[k] for k in keys}


class ReplayBatch:
    """Synchronous finite horizon. Mask transitions after termination with alive."""
    horizon = 18

    def __init__(self, pack, mode='fleet', lag=.45, ttl=30):
        if mode not in MODES or not (0 < lag <= 1) or ttl < 0 or ttl >= 999:
            raise ValueError('invalid observation or dynamics setting')
        self.pack, self.mode, self.lag, self.ttl = pack, mode, lag, ttl
        n = len(pack['speed'])
        tr = pack['tr']
        if (tr.ndim != 4 or tr.shape[:2] != (n, 19) or tr.shape[2] < 2
                or tr.shape[-1] != 7 or pack['grid'].shape != (n, 161, 181)):
            raise ValueError('invalid replay pack dimensions')
        if 'supported' in pack and (pack['supported'].shape != (n, 18, tr.shape[2])
                                    or pack['supported'].dtype != bool):
            raise ValueError('expected boolean scoring mask for each segment and contact')
        if np.any(pack['speed'] <= 0) or not np.all(np.isfinite(pack['speed'])):
            raise ValueError('positive reference speeds required')

    def reset(self, ids):
        self.ids = np.asarray(ids, dtype=int)
        if (self.ids.ndim != 1 or not self.ids.size or np.any(self.ids < 0)
                or np.any(self.ids >= len(self.pack['speed']))):
            raise ValueError('expected a nonempty vector of scenario indices')
        n = len(self.ids)
        self.row = np.arange(n)
        self.ref = self.pack['speed'][self.ids]
        self.x, self.y, self.h, self.ret = np.zeros((4, n), dtype='f')
        self.v = self.ref.copy()
        self.alive = np.ones(n, bool)
        self.close, self.bank, self.success = np.zeros((3, n), bool)
        self.dmin = np.full(n, np.inf, dtype='f')
        self.steps = np.zeros(n, int)
        self.i = 0
        return self.observe()

    def _margin(self, x, y):
        u = np.rint(x * .1).astype(int) + 20
        v = np.rint(y * .1).astype(int) + 80
        ids = self.ids.reshape((-1,) + (1,) * (x.ndim - 1))
        inside = (u >= 0) & (u <= 180) & (v >= 0) & (v <= 160)
        return self.pack['grid'][ids, v.clip(0, 160), u.clip(0, 180)] * inside

    def _advance(self, v, h, ref, a):
        v = v + self.lag * (ref * POWER[a] - v)
        h = h + self.lag * (HEADING[a] - h)
        return v, h, 10 * v * np.cos(h), 10 * v * np.sin(h)

    def observe(self):
        r = self.pack['tr'][self.ids, self.i]
        visible = r[..., 6] <= self.ttl
        x = r[..., 2] - self.x[:, None]
        y = r[..., 3] - self.y[:, None]
        vx, vy = r[..., 4], r[..., 5]
        u = vx - (self.v * np.cos(self.h))[:, None]
        w = vy - (self.v * np.sin(self.h))[:, None]
        tc = (-(x*u+y*w)/(u*u+w*w+1e-6)).clip(0, 80)
        dc = (x+u*tc)**2 + (y+w*tc)**2
        dist = x*x + y*y
        v, h = self.v[:, None], self.h[:, None]
        px, py = np.zeros((2, len(r), 6), 'f')
        margin = np.full_like(px, 250)
        project = self.mode not in ('near', 'cpa', 'set')
        if project:
            risk = np.full((2, len(r), 6, x.shape[1]), np.inf, 'f')
        for j in range(1, min(8, self.horizon-self.i)+1):
            v, h, dx, dy = self._advance(v, h, self.ref[:, None], slice(None))
            px += dx
            py += dy
            np.minimum(margin, self._margin(self.x[:, None]+px, self.y[:, None]+py), out=margin)
            if project and (j % 2 == 0 or j == self.horizon-self.i):
                d2 = ((x+10*j*vx)[:, None, :]-px[..., None])**2
                d2 += ((y+10*j*vy)[:, None, :]-py[..., None])**2
                win = risk[(j-1)//4]
                np.minimum(win, d2, out=win)
        self.chart = margin
        base = np.column_stack((self.ref/7, self.v/self.ref, self.h/.45, self.y/150,
                                self.x/(180*self.ref), self.i/18+0*self.x,
                                margin.clip(0, 150)/150 if self.mode != 'nochart' else margin*0))
        if project:
            risk += np.where(visible[:, None, :], np.float32(0), np.float32(np.inf))
        if self.mode in ('near', 'cpa', 'closest', 'pair', 'sorted', 'identity'):
            key = dist if self.mode == 'near' else dc if self.mode == 'cpa' else risk.min(axis=(0, 2))
            pick = np.argsort(np.where(visible, key, np.inf), axis=1, kind='stable')[:, :2]
            rows = self.row[:, None]
            pick = np.take_along_axis(pick, np.argsort(dist[rows, pick], axis=1), axis=1)
        if self.mode == 'set':
            feats = np.stack((x/800, y/800, u/8, w/8, tc/80, np.sqrt(dc)/400, visible), axis=2)
            obs = np.where(visible[..., None], feats, 0).reshape(len(r), -1)
        elif self.mode in ('near', 'cpa', 'closest'):
            def take(a):
                return np.where(visible[rows, pick], a[rows, pick], 0)
            obs = np.stack([take(x)/800, take(y)/800, take(u)/8, take(w)/8,
                            take(tc)/80, np.sqrt(take(dc))/400], axis=2).reshape(len(r), 12)
        else:
            if self.mode in ('pair', 'sorted', 'identity'):
                risk = np.take_along_axis(risk, pick[None, :, None, :], axis=-1)
            d = np.sqrt(risk.min(axis=-1))
            if self.mode == 'sorted':
                d.sort(axis=2)
            if self.mode == 'identity':
                d = np.sqrt(risk.min(axis=0)).transpose(2, 0, 1)
            if self.mode == 'merged':
                d[0] = d.min(axis=0)
                d[1] = np.inf
            if self.mode == 'late':
                d[0] = np.inf
            if self.mode == 'early':
                d[1] = np.inf
            obs = (1 - np.minimum(d, 300)/300).transpose(1, 0, 2).reshape(len(r), 12)
        return np.column_stack((base, obs)).astype('f')

    def step(self, action):
        """Return next observation, rewards and absorbing done mask. No terminal bootstrap."""
        if self.i >= self.horizon:
            raise RuntimeError('reset required')
        a = np.asarray(action)
        if a.shape != self.ids.shape or a.dtype.kind not in 'iu' or np.any((a < 0) | (a > 5)):
            raise ValueError('one action index in [0,5] per row required')
        v, h, dx, dy = self._advance(self.v, self.h, self.ref, a)
        r = self.pack['tr'][self.ids, self.i, :, :2]
        q = self.pack['tr'][self.ids, self.i+1, :, :2]
        x, y = r[..., 0]-self.x[:, None], r[..., 1]-self.y[:, None]
        u = q[..., 0]-r[..., 0]-dx[:, None]
        w = q[..., 1]-r[..., 1]-dy[:, None]
        t = (-(x*u+y*w)/(u*u+w*w+1e-8)).clip(0, 1)
        d2 = (x+t*u)**2+(y+t*w)**2
        if 'supported' in self.pack:
            ok = self.pack['supported'][self.ids, self.i]
            d2 = np.where(ok, d2, np.inf)
        d = np.sqrt(d2.min(axis=1))
        f = np.arange(1, 9, dtype='f')/8
        m = self._margin(self.x[:, None]+dx[:, None]*f, self.y[:, None]+dy[:, None]*f).min(axis=1)
        active = self.alive
        self.steps += active
        self.dmin = np.where(active, np.minimum(d, self.dmin), self.dmin)
        self.close |= active & (d < 60)
        self.bank |= active & (m < 20)
        self.x += dx * active
        self.y += dy * active
        self.i += 1
        failure = self.close | self.bank
        self.success = ((self.i == self.horizon) & ~failure & (self.x >= 144*self.ref)
                        & (np.abs(self.y) <= 100) & (self.dmin >= 150))
        reward = (.24*dx/(10*self.ref) - .04*np.abs(self.y)/100 - .08*np.abs(h-self.h)
                  - 1.25*np.maximum(0, 1-d/180) - .3*np.maximum(0, 1-m/60)
                  - 6*failure + 4*self.success)
        if self.i == self.horizon:
            reward -= 2*((self.x < 144*self.ref) | (np.abs(self.y) > 100))
        reward = (reward*active).astype('f')
        self.ret += reward
        self.v, self.h = np.where(active, v, self.v), np.where(active, h, self.h)
        self.alive = active & ~failure & (self.i < self.horizon)
        obs = self.observe() if self.i < self.horizon else np.zeros((len(a), 12 + 7*r.shape[1] if self.mode == 'set' else 24), 'f')
        return obs, reward, ~self.alive
