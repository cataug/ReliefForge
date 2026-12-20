"""Finite metrology-constrained Pareto selection. Only a source profile enters select()."""
import json
from functools import lru_cache
import numpy as np
from scipy.interpolate import BPoly, BSpline, PPoly
import core as g
import moo
import measure as m

DIM = ("H", "W", "A")
FIELDS = ("depth_um", "width_um", "area_um2")
EPS = 1e-10  # round-off in percentage points, never an engineering tolerance
# active tolerance dimensions, objectives, restriction to a basis
MODES = {
    "mc": ("HWA", "FGS", None),
    "minus_H": ("WA", "FGS", None),
    "minus_W": ("HA", "FGS", None),
    "minus_A": ("HW", "FGS", None),
    "mc_F": ("HWA", "F", None),
    "mc_FG": ("HWA", "FG", None),
    "mc_spl5": ("HWA", "FGS", "spl5"),
    "mc_ber5": ("HWA", "FGS", "ber5"),
}
SWEEP = (2, 5, 10, 15, 20)

@lru_cache(None)
def power_basis(basis):
    """Polynomial pieces on [0,1]; end amplitudes are zero for every candidate."""
    n = int(basis[-1])
    basis_columns = np.eye(n+2)[:,1:-1]
    pieces = []
    for c in basis_columns.T:
        if basis.startswith("ber"):
            pp = PPoly.from_bernstein_basis(BPoly(c[:,None], [0.,1.]))
        else:
            knots = np.r_[np.zeros(4), np.linspace(0,1,n)[1:-1], np.ones(4)]
            pp = PPoly.from_spline(BSpline(knots,c,3))
        positive = np.diff(pp.x)>0
        pieces.append(pp.c[:,positive])
    return np.unique(pp.x), np.stack(pieces,axis=2)

def continuous(basis, native, width):
    """Maximum over endpoints, all knots and real stationary points. Exact piecewise integral."""
    knots, T = power_basis(basis)
    p = PPoly.construct_fast(np.ascontiguousarray(T @ np.asarray(native, float)),knots,False)
    stationary = p.derivative().roots(extrapolate=False)
    stationary = stationary[np.isfinite(stationary) & (stationary>=0.) & (stationary<=1.)]
    values = p(knots)
    high = max(float(values.max()), float(p(stationary).max()) if len(stationary) else 0.)
    # Nonnegative basis. A zero at an interior break disconnects the proposed groove.
    connected = bool(high>0 and np.all(values[1:-1]>0))
    return high, float(width*p.integrate(0.,1.)), connected

def descriptor(basis, native, curve, width, reference):
    H,W,A = map(float,reference)
    g.require(min(H,W,A,width)>0 and np.isfinite([H,W,A,width]).all(),"Degenerate reference")
    g.require(np.isfinite(curve).all() and np.min(native)>=0 and len(curve)==101,"Invalid fit")
    hg = float(curve.max())
    ag = float(width * (curve[:-1]+curve[1:]).sum()/200)
    h,a,connected = continuous(basis,native,width)
    errors = [100*max(abs(h/H-1),abs(hg/H-1)),100*abs(width/W-1),
              100*max(abs(a/A-1),abs(ag/A-1))]
    return dict(H_grid=hg,A_grid=ag,H_cont=h,A_cont=a,W=float(width),
                H_ref=H,W_ref=W,A_ref=A,connected=int(connected),
                **dict(zip(("err_"+k+"_pct" for k in DIM),errors)))

def get_ref(p):
    return tuple(float(p[k]) for k in FIELDS)

def tolerance(values):
    eps = np.asarray(values,float)
    if eps.shape!=(3,) or not np.isfinite(eps).all() or np.any(eps<0) or np.any(eps>=100):
        raise ValueError("Expected three finite percentages in [0,100), order H W A")
    return eps

def screen(rows, ref):
    """Restore and check all 54 representations against exactly the same measured source."""
    g.require([r["configuration"] for r in rows]==moo.CODES,"Unexpected candidate order")
    out = []
    for row,(geom,basis,penalty) in zip(rows,moo.PARAMS):
        g.require((row["geometry"],row["basis"],float(row["penalty"]))==(geom,basis,penalty),
                  "Configuration mismatch")
        native = np.asarray(json.loads(row["native"]),float)
        y = moo.basis(basis) @ native
        L,R = float(row["left_um"]),float(row["right_um"])
        d = descriptor(basis,native,y,R-L,get_ref(ref))
        ratios = [d["H_grid"]/d["H_ref"],d["A_grid"]/d["A_ref"]]
        g.require(np.allclose(ratios,[float(row["height_ratio"]),float(row["area_ratio"])],
                              atol=2e-8,rtol=2e-8),"4.5 source ratios changed")
        v = [float(row[k]) if row[k] else None for k in "FGS"]
        g.require(all(x is None for x in v) or all(x is not None and np.isfinite(x) and x>=0
                  for x in v),"Inconsistent objectives")
        out.append(dict(id=ref["id"],part=ref["part"],configuration=row["configuration"],
            geometry=geom,basis=basis,penalty=penalty,native=native.tolist(),
            left_um=L,right_um=R,ref_intercept_um=float(row["ref_intercept_um"]),
            ref_slope=float(row["ref_slope"]),**{q:float(row[q]) for q in g.C_KEYS},
            **dict(zip("FGS",v)),**d))
    return out

class Pool:
    def __init__(self, rows, splits):
        self.rows = rows
        self.splits = int(splits)
        self.f = np.array([[r[k] for k in "FGS"] for r in rows],float)
        self.e = np.array([[r["err_"+k+"_pct"] for k in DIM] for r in rows],float)
        self.ok = np.array([bool(r["connected"]) for r in rows])
        self.b = np.array([r["basis"] for r in rows])
        g.require(np.isfinite(self.e).all() and (self.e>=0).all(),"Invalid measurement errors")
        g.require(0<=self.splits<=10 and (np.isfinite(self.f).all() if self.splits>=2 else
                  np.isnan(self.f).all()),"Inner split count disagrees with scores")

    def decide(self, eps, mode="mc"):
        eps = tolerance(eps)
        dims, objectives, basis = MODES[mode]
        ok = self.ok.copy()
        if basis:
            ok &= self.b==basis
        for k in dims:
            d = DIM.index(k)
            ok &= self.e[:,d] <= eps[d]+EPS
        eligible = ok & (self.splits>=2)
        inds = np.flatnonzero(eligible)
        front = np.zeros(len(ok),bool)
        regret = np.full(len(ok),np.nan)
        ci = None
        if not len(inds):
            status = "NO_INNER_CV" if self.splits<2 else "NO_FEASIBLE"
        else:
            v = self.f[inds][:,["FGS".index(x) for x in objectives]]
            floor = v.min(0)
            r = (v-floor)/(floor+0.01)
            front[inds] = moo.nondominated(v)
            regret[inds] = r.max(1)+0.01*r.sum(1)
            ci = int(np.argmin(np.where(front,regret,np.inf)))
            status = "ACCEPT"
            g.require(front[ci] and eligible[ci],"Selected a dominated or unsafe model")
        rec = dict(method=mode,state=status,cv_splits=self.splits,
                   n_constraints_ok=int(ok.sum()),n_eligible=len(inds),n_front=int(front.sum()),
                   eps_H_pct=eps[0],eps_W_pct=eps[1],eps_A_pct=eps[2],
                   configuration=None if ci is None else self.rows[ci]["configuration"],
                   regret=None if ci is None else regret[ci])
        return ci,rec,eligible,front,regret

def selftest():
    from scipy.special import comb
    # Analytic continuous maximum between the 101 evaluation sites.
    n=8
    u=3/n
    h=comb(n,3)*u**3*(1-u)**5
    c=np.array([0.,0.,1.,0.,0.,0.,0.])
    y=moo.basis("ber7")@c
    d=descriptor("ber7",c,y,9.,(y.max(),9.,1.))
    g.require(abs(d["H_cont"]-h)<1e-12 and d["H_cont"]>d["H_grid"]
              and abs(d["A_cont"]-1)<1e-12,"Bernstein extremum/integral")
    err=[]
    for b in moo.BASES:
        c=np.arange(1,int(b[-1])+1,dtype=float)
        h,a,ok=continuous(b,c,7.3)
        knots,t=power_basis(b)
        grid=PPoly(t@c,knots)(m.U)
        err.append(float(abs(grid-moo.basis(b)@c).max()))
        g.require(ok and h+1e-10>=max(grid) and a>0,"Continuous maximum")
    g.require(max(err)<1e-10,"Basis conversion")
    def fake(i,f,h,w,a):
        return dict(configuration=str(i),basis="spl5",connected=1,F=f[0],G=f[1],S=f[2],
                    err_H_pct=h,err_W_pct=w,err_A_pct=a)
    r = [fake(0,[0,0,0],5.01,0,0),fake(1,[1,1,1],5,5,5),
         fake(2,[1,1,2],2,2,2),fake(3,[0,0,0],0,6,0),fake(4,[0,0,0],0,0,6)]
    p=Pool(r,2)
    choice=p.decide([5]*3)
    g.require(choice[0]==1 and choice[3].tolist()==[False,True,False,False,False],"Pareto/tolerance")
    for mode,i in [("minus_H",0),("minus_W",3),("minus_A",4)]:
        g.require(p.decide([5]*3,mode)[0]==i,mode)
    g.require(p.decide([1]*3)[1]["state"]=="NO_FEASIBLE","Unsafe fallback")
    z=Pool([dict(x,F=None,G=None,S=None) for x in r],1)
    g.require(z.decide([5]*3)[1]["state"]=="NO_INNER_CV","Unsafe inner backup")
    g.require(not continuous("spl7",np.array([1.,0,0,0,0,0,0]),10)[2],"Disconnected support")
    return dict(continuous_peak=d["H_cont"],basis_max_abs=max(err),strict_gate="PASS",
                disconnected_rejected=True)
