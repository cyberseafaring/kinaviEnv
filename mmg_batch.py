"""MMG AIS replay. Build vessels/mmg/kernel.cpp as described in RESEARCH.md."""
import ctypes as ct
from pathlib import Path
import numpy as np
P,I=ct.c_void_p,ct.c_int
MODES=('state','lag','mmg','hull','sorted','pair','instant','cpa','shared','recover','linear','center','lagged')
HEADING=np.deg2rad(np.array([-25,0,25]*2))
POWER=np.array([1]*3+[.6]*3)
def load_pack(path):
    with np.load(path) as z:return {k:np.ascontiguousarray(z[k]) for k in z}
def load_kernel(path):
    lib=ct.CDLL(str(Path(path).resolve()))
    lib.execute.argtypes=[I,I,I,P,P,P,P,P,P,P,P,I,P];lib.execute.restype=None
    lib.observe.argtypes=[I,I,I,P,P,P,P,P,P,P,I,P,P];lib.observe.restype=None
    return lib

def hull(pack,gain=3.6,damping=1.):
    v,l,b,d=pack['vessel'].T.astype(float)
    return np.ascontiguousarray(np.column_stack([v,l,b,d,l*0+.014,l*0+.35,1.76*np.sqrt(320/l),l*0+gain,l*0+damping]))

class ReplayBatch:
    """180 s synchronous batch. Supply an explicitly compiled local kernel and numeric pack."""
    def __init__(self,pack,mode='hull',kind=2,scale=1.,planning=False,*,kernel):
        self.lib=kernel
        if kind not in range(7) or not 0 < scale <= 5:
            raise ValueError('invalid feedback mode or rudder slew rate')
        shape=pack['vessel'].shape
        if len(shape)!=2 or shape[1]!=4 or not shape[0] or not np.isfinite(pack['vessel']).all() or np.any(pack['vessel']<=0):
            raise ValueError('positive finite [speed,length,beam,draft] required')
        self.mode=MODES.index(mode)
        self.kind=kind
        self.plan=planning
        self.pack=pack
        self.hull=hull(pack,3.6,1.)
        self.hull[:,6]*=scale
        self.tr=pack['tr'];self.grid=pack['grid']
        if self.tr.ndim!=4: raise ValueError('expected 4-D contact array')
        self.m=self.tr.shape[2];n=len(self.hull)
        if not (self.tr.shape==(n,19,self.m,10) and self.tr.flags.c_contiguous and self.tr.dtype==np.float32 and self.m>=1 and np.isfinite(self.tr).all()):
            raise ValueError('invalid contiguous float32 tracks')
        if kind>=4 and (not np.isin(self.tr[:,:,0,6],[1001,1002]).all() or self.tr[:,:,0,7].any()):
            raise ValueError('fitted response requires a hidden, unscored reference in slot zero')
        if not (self.grid.shape==(n,161,181) and self.grid.flags.c_contiguous and self.grid.dtype==np.uint8):
            raise ValueError("invalid contiguous uint8 grid")
    def reset(self,ids):
        self.ids=np.ascontiguousarray(ids,dtype=np.int32);n=self.n=len(ids);self.i=0
        if not (n and self.ids.shape==(n,) and self.ids.min()>=0 and self.ids.max()<len(self.hull)):
            raise ValueError('invalid scene indices')
        self.ref=self.hull[self.ids,0]
        self.q=np.zeros((n,8));self.q[:,3]=self.ref;self.q[:,7]=1.
        self.x,self.y,self.h,self.v=self.q.T[:4]
        self.shift=np.zeros((n,self.m,4))
        self.stats=np.zeros((n,12));self.stats[:,:3]=500
        self.alive=np.ones(n,bool);self.ret=np.zeros(n);self.steps=np.zeros(n,int)
        self.close,self.bank,self.success=np.zeros((3,n),bool)
        self.dmin=self.stats[:,0]
        self.progress=np.zeros(n)
        return self.observe()
    def args(self,live):
        return (self.n,self.m,self.i,*[x.ctypes.data for x in (self.ids,self.hull,self.tr,self.grid,self.q,self.shift)],live.ctypes.data)
    def observe(self):
        if self.i>=18: raise RuntimeError('reset required')
        obs=np.zeros((self.n,30),'f')
        live=self.alive.astype('i')
        self.features=np.zeros((self.n,6,10),'f') if self.plan else None
        self.lib.observe(*self.args(live),self.mode,obs.ctypes.data,self.features.ctypes.data if self.plan else None)
        return obs
    def step(self,a):
        if self.i>=18: raise RuntimeError('reset required')
        a=np.ascontiguousarray(a,dtype='i')
        if not (a.shape==(self.n,) and a.min()>=0 and a.max()<6):
            raise ValueError('expected one action in [0,5] per row')
        act=self.alive
        live=act.astype('i');prev=self.q.copy()
        stats=np.zeros_like(self.stats);stats[:,:3]=500
        self.lib.execute(*self.args(a),live.ctypes.data,self.kind,stats.ctypes.data)
        self.stats[:,:3]=np.minimum(self.stats[:,:3],stats[:,:3])
        self.stats[:,4:10]+=stats[:,4:10]
        for k in (3,10,11):self.stats[:,k]=np.maximum(self.stats[:,k],stats[:,k])
        self.i+=1;self.steps+=act
        self.close|=act&(stats[:,0]<=0);self.bank|=act&(stats[:,2]<10)
        fail=self.close|self.bank
        self.progress=self.x/(180*self.ref)
        task=(self.progress>=.8)&(abs(self.y)<=100)
        self.success=(self.i==18)&~fail&task&(self.dmin>=60)
        r=.24*(self.x-prev[:,0])/(10*self.ref)-.05*abs(self.y)/100-.1*stats[:,7]
        r-=1.3*np.maximum(0,1-stats[:,0]/110)+.45*np.maximum(0,1-stats[:,2]/45)
        r+=-6.*fail+4.*self.success-2.*((self.i==18)&~task)
        r=(r*act).astype('f');self.ret+=r
        self.alive=act&~fail&(self.i<18)
        if not np.isfinite(self.q).all():raise ValueError('unstable motion')
        return self.observe() if self.i<18 else np.zeros((self.n,30),'f'),r,~self.alive

    def continuations(self, held=False):
        """Return [N,6,3,8] summaries for held or 20/50/80 s turn-and-release commands.

        Channels: hull gaps (0-40,40-90,90-140 s), minimum chart margin, forecast
        total progress, terminal y, local progress, terminal heading. Held mode uses 80 s.
        Empty gap windows return 400 m. A dead row is all zeros. Use only with a new kernel.
        """
        if self.i >= 18:
            raise RuntimeError('reset required')
        self.lib.preview.argtypes = [I,I,I,P,P,P,P,P,P,P,I,P]
        self.lib.preview.restype = None
        live = self.alive.astype('i')
        output = np.zeros((self.n, 6, 3, 8), dtype='f')
        self.lib.preview(*self.args(live), int(held), output.ctypes.data)
        return output

    def recovery(self, *, kernel=None):
        """Forecast one command then heading/rpm recovery. Does not advance time.

        [batch,6,10] = gap, chart margin, progress, y, heading, time to minimum
        gap, relative y and target vx, vy, report age there. Uses only current
        visible contacts. Gap 400 and time 0 mark the absence of a closer target.
        An optional compatible kernel allows separate prediction and execution.
        """
        if not hasattr(self, 'i') or not 0 <= self.i < 18:
            raise RuntimeError('reset required')
        lib = self.lib if kernel is None else kernel
        lib.recovery.argtypes = [I,I,I,P,P,P,P,P,P,P,P]
        lib.recovery.restype = None
        live = self.alive.astype('i')
        output = np.zeros((self.n, 6, 10), dtype='f')
        lib.recovery(*self.args(live), output.ctypes.data)
        return output

    def fork(self, rows):
        """Copy selected episode prefixes, including controller and traffic state.

        Static records are shared. Use repeated rows for matched interventions.
        Observations are recomputed at the next step.
        """
        from copy import copy
        ix = np.asarray(rows)
        if (not hasattr(self, "n") or ix.ndim != 1 or not ix.size or ix.dtype.kind not in 'iu'
                or ix.min() < 0 or ix.max() >= self.n or self.i >= 18):
            raise ValueError('expected valid episode rows before horizon')
        z = copy(self)
        z.ids = self.ids[ix].copy()
        z.n = len(ix)
        for name in ('ref','q','shift','alive','ret','steps','stats','bank','close','success'):
            setattr(z, name, getattr(self, name)[ix].copy())
        z.x,z.y,z.h,z.v = z.q.T[:4]
        z.dmin = z.stats[:,0]
        for name in ('features','prior','progress'):
            if hasattr(self, name) and getattr(self, name) is not None:
                setattr(z, name, getattr(self, name)[ix].copy())
        return z

    def visible_clearance(self, *, kernel=None):
        """Current observed hull gap in metres, capped at 340 m.

        Returns NaN for inactive rows and 340 m for an empty visible set.
        Uses only current estimated positions, target velocities and shifts.
        This is distinct from the interval scoring statistic dmin.
        """
        if not hasattr(self, "i") or not 0 <= self.i < 18:
            raise RuntimeError("reset required")
        lib = self.lib if kernel is None else kernel
        lib.visible_clearance.argtypes = [I,I,I,P,P,P,P,P,P,P,P]
        lib.visible_clearance.restype = None
        live = self.alive.astype("i")
        gap = np.full(self.n, np.nan, dtype=np.float64)
        lib.visible_clearance(*self.args(live), gap.ctypes.data)
        return gap

    def report_envelope(self, reports, *, kernel=None):
        """Recovery clearances from separate current reports in the local frame.

        Input [batch, targets, 9]: x, y (extrapolated to now), vx, vy, age,
        length, beam, heading-x, heading-y. Set unknown headings to (0,0)
        and padding length to zero. SI units. Do not pass scoring endpoints.
        Output [batch,6,3,6]: moving aged 30-90 s, slow current, slow aged;
        nominal / outer disk / inner disk gaps, time, age and heading availability
        at the outer-disk minimum. Gaps capped at 340 m. Not a safety bound.
        """
        if not hasattr(self, "i") or not 0 <= self.i < 18:
            raise RuntimeError("reset required")
        rows = np.ascontiguousarray(reports, dtype=np.float32)
        if rows.ndim != 3 or rows.shape[0] != self.n or rows.shape[2] != 9:
            raise ValueError("expected [batch, targets, 9]")
        if (not np.isfinite(rows).all() or (rows[..., 4:7] < 0).any()
                or (rows[..., 5] < rows[..., 6]).any()
                or ((rows[..., 5] > 0) & (rows[..., 6] <= 0)).any()):
            raise ValueError("invalid dimensions, age or nonfinite report")
        lib = self.lib if kernel is None else kernel
        lib.report_envelope.argtypes = [I,I,I,P,P,P,P,P,P]
        lib.report_envelope.restype = None
        live = self.alive.astype('i')
        result = np.zeros((self.n, 6, 3, 6), 'f')
        result[..., :3] = 340.
        lib.report_envelope(self.n, rows.shape[1], self.i, self.ids.ctypes.data,
                            self.hull.ctypes.data, self.q.ctypes.data, rows.ctypes.data,
                            live.ctypes.data, result.ctypes.data)
        result[~self.alive] = np.nan
        return result
