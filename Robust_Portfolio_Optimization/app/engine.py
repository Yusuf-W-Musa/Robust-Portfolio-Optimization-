"""Optimization functions extracted from master notebook cells 30, 33, 57 and 65.
The historical notebooks remain the source of the primary experiment. No notebook is executed by the app.
"""
import numpy as np
import pandas as pd
import time
from dataclasses import dataclass
from scipy.optimize import minimize
from threading import RLock
DAYS=252
LOCK=RLock()
def psd(m):
    m=(m+m.T)/2; vals,Q=np.linalg.eigh(m)
    if vals.min() < -1e-8*max(1.,abs(vals).max()): raise ValueError('Materially non-PSD covariance')
    return (Q*np.maximum(vals,0))@Q.T

def long_run_cov(v,lags=5):
    y=np.asarray(v,float); y=y-y.mean(axis=0); n=len(y); out=y.T@y/n
    for l in range(1,min(lags,n-1)+1):
        g=y[l:].T@y[:-l]/n; out+=(1-l/(lags+1))*(g+g.T)
    return psd(out)

@dataclass
class Params:
    mu:np.ndarray; cov:np.ndarray; V:np.ndarray; A:np.ndarray; se:np.ndarray; n:int; first:pd.Timestamp; last:pd.Timestamp

def estimate_parameters(frame):
    v=frame.to_numpy(float); n=len(v)
    if n<=v.shape[1] or not np.isfinite(v).all(): raise ValueError('Invalid estimation sample')
    cov=psd(DAYS*np.cov(v,rowvar=False,ddof=1)); V=psd(DAYS**2*long_run_cov(v)/n)
    eig,Q=np.linalg.eigh(V); A=Q*np.sqrt(np.maximum(eig,0))
    return Params(DAYS*v.mean(axis=0),cov,V,A,np.sqrt(np.maximum(np.diag(V),0)),n,frame.index[0],frame.index[-1])



try:
    import gurobipy as gp
    from gurobipy import GRB
    try:
        env=gp.Env(empty=True); env.setParam('OutputFlag',0); env.start(); BACKEND='gurobi'
    except gp.GurobiError as e: BACKEND='scipy'; print('Gurobi environment unavailable:',e)
except ImportError: BACKEND='scipy'; print('Gurobi not installed; SciPy fallback selected.')
print('Backend:',BACKEND)

def penalty(x,p,kind,k):
    if kind=='box': return k*(p.se@x)
    if kind=='ellipsoid': return k*np.linalg.norm(p.A.T@x)
    return 0.
def nominal(x,p,lam): return float(p.mu@x-lam*x@p.cov@x)
def value_grad(x,p,kind,lam,k):
    f=-nominal(x,p,lam); g=2*lam*p.cov@x-p.mu
    if kind=='box': f+=k*p.se@x; g+=k*p.se
    elif kind=='ellipsoid' and k:
        norm=np.linalg.norm(p.A.T@x); f+=k*norm
        if norm>1e-14: g+=k*(p.V@x)/norm
    return float(f),g

def gap_bound(x,p,kind,lam,k,cap):
    _,g=value_grad(x,p,kind,lam,k); v=np.zeros(len(x)); remaining=1.
    for j in np.argsort(g):
        v[j]=min(cap,remaining); remaining-=v[j]
        if remaining<=1e-12: break
    return max(0.,float(g@(x-v)))

def solve_portfolio(p,kind='nominal',lam=5.,k=0.,cap=1.,backend=None):
    backend=backend or BACKEND; n=len(p.mu)
    if kind not in {'nominal','box','ellipsoid'} or not(np.isfinite([lam,k,cap]).all() and lam>0 and k>=0 and 1/n-1e-12<=cap<=1): raise ValueError('Invalid parameters or infeasible cap')
    ts=time.perf_counter()
    if backend == 'gurobi':
        with gp.Model(env=env) as model:

            # Solver configuration
            model.Params.NonConvex = 0
            model.Params.Threads = 1
            model.Params.NumericFocus = 2
            model.Params.FeasibilityTol = 1e-9
            model.Params.OptimalityTol = 1e-9
            model.Params.BarConvTol = 1e-8
            model.Params.BarQCPConvTol = 1e-8

            # Numerical scaling
            objective_scale = 100.0
            cone_scale = 10.0

            # Decision variables
            x = model.addMVar(
                n, lb=0, ub=cap, name='weight'
            )

            # Budget constraint
            model.addConstr(x.sum() == 1)

            # Nominal objective
            obj = p.mu @ x - lam * (x @ p.cov @ x)

            # Box uncertainty
            if kind == 'box':
                obj -= k * (p.se @ x)

            # Ellipsoidal uncertainty
            if kind == 'ellipsoid' and k:
                z = model.addMVar(
                    n, lb=-GRB.INFINITY, name='z'
                )

                t = model.addVar(lb=0, name='t')

                model.addConstr(
                    z == cone_scale * p.A.T @ x
                )

                model.addQConstr(
                    (z @ z).item() <= t * t
                )

                obj -= (k / cone_scale) * t

            # Solve the scaled model
            model.setObjective(
                objective_scale * obj,
                GRB.MAXIMIZE
            )

            model.optimize()

            if model.Status not in (
                GRB.OPTIMAL, GRB.SUBOPTIMAL
            ) or model.SolCount == 0:
                raise RuntimeError(
                    f'Gurobi status {model.Status}, '
                    f'model={kind}, lambda={lam}, '
                    f'k={k}, window_end={p.last}'
                )

            w = x.X.copy()

            # Restore original objective units
            reported = float(
                model.ObjVal / objective_scale
            )

            status = (
                'OPTIMAL'
                if model.Status == GRB.OPTIMAL
                else 'SUBOPTIMAL - independent check required'
            )

            iterations = float(
                model.IterCount + model.BarIterCount
            )
    elif backend=='scipy':
        result=minimize(lambda w:value_grad(w,p,kind,lam,k),np.full(n,1/n),jac=True,method='SLSQP',bounds=[(0,cap)]*n,constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(n)},options={'ftol':1e-13,'maxiter':500})
        if not result.success: raise RuntimeError(result.message)
        w=result.x.copy(); reported=-float(result.fun); status='SLSQP success'; iterations=result.nit
    else: raise ValueError('Unknown backend')
    calc=nominal(w,p,lam)-penalty(w,p,kind,k); gap=gap_bound(w,p,kind,lam,k,cap)
    if abs(w.sum()-1)>1e-7 or w.min()<-1e-8 or w.max()>cap+1e-8 or abs(calc-reported)>2e-6 or gap>2e-5: raise RuntimeError(f'Feasibility/objective/KKT check failed: gap={gap:.3g}')
    return w,{'backend':backend,'status':status,'seconds':time.perf_counter()-ts,'iterations':iterations,'objective':calc,'reported_objective':reported,'gap_bound':gap,'nominal_utility':nominal(w,p,lam),'penalty':penalty(w,p,kind,k)}

from itertools import combinations
from scipy.optimize import milp, Bounds, LinearConstraint

INTEGER_TOL = 2e-5

def allowed_counts(n, m, lo, hi):
    if not (isinstance(m, (int, np.integer)) and 1 <= m <= n and 0 < lo <= hi <= 1):
        raise ValueError('Invalid cardinality policy')
    counts = [q for q in range(1, m+1) if q*lo <= 1+1e-12 and q*hi >= 1-1e-12]
    if not counts:
        raise ValueError('Infeasible cardinality policy')
    return counts

def integer_utility(w, p, lam, k):
    a = p.mu-k*p.se
    return float(a@w-lam*w@p.cov@w), a-2*lam*p.cov@w

def support_qp(p, lam, k, ids, lo, hi):
    ids = np.asarray(ids, int); q = len(ids)
    if q*lo > 1+1e-12 or q*hi < 1-1e-12:
        raise ValueError('Infeasible support')
    a = (p.mu-k*p.se)[ids]; S = p.cov[np.ix_(ids,ids)]
    if abs(q*hi-1)<1e-12 or abs(q*lo-1)<1e-12:
        u = np.full(q,1/q)
    else:
        result = minimize(lambda u: (float(lam*u@S@u-a@u), 2*lam*S@u-a), np.full(q,1/q),
                          jac=True, method='SLSQP', bounds=[(lo,hi)]*q,
                          constraints={'type':'eq','fun':lambda u:u.sum()-1,'jac':lambda u:np.ones(q)},
                          options={'ftol':1e-13,'maxiter':500})
        if not result.success: raise RuntimeError('Support QP: '+str(result.message))
        u = result.x
    w = np.zeros(len(p.mu)); w[ids] = u
    f,g = integer_utility(w,p,lam,k)
    # Concavity and exact linear maximization on the fixed support certify its upper bound.
    v=np.full(q,lo); remaining=1-q*lo
    for j in np.argsort(-g[ids]):
        take=min(hi-lo,remaining); v[j]+=take; remaining-=take
        if remaining<=1e-12: break
    return w, f, f+max(0.,float(g[ids]@(v-u)))

def enumerate_cardinality(p,lam,k,m,lo,hi):
    counts=allowed_counts(len(p.mu),m,lo,hi); best=None; upper=-np.inf
    for q in counts:
        for ids in combinations(range(len(p.mu)),q):
            w,f,b=support_qp(p,lam,k,ids,lo,hi); upper=max(upper,b)
            if best is None or f>best[1]: best=(w,f)
    return best[0],best[1],upper

def verify_integer(w,y,p,lam,k,m,lo,hi,reported,bound):
    f,_=integer_utility(w,p,lam,k)
    if (not np.isfinite(w).all() or not np.isfinite(y).all() or abs(w.sum()-1)>1e-7 or
        np.max(abs(y-np.round(y)))>1e-6 or y.min()<-1e-7 or y.max()>1+1e-7 or
        y.sum()>m+1e-7 or np.any(w<lo*y-1e-7) or np.any(w>hi*y+1e-7) or
        abs(f-reported)>2e-6 or not np.isfinite(bound) or bound<f-2e-6):
        raise RuntimeError('Integer feasibility, objective or bound check failed')
    return f,max(0.,bound-f)

def solve_cardinality(p,lam,k,m,lo=.02,hi=.25,backend=None,time_limit=8.):
    n=len(p.mu); counts=allowed_counts(n,m,lo,hi); backend=backend or BACKEND
    if not(np.isfinite([lam,k,time_limit]).all() and lam>0 and k>=0 and time_limit>0):
        raise ValueError('Invalid integer solver settings')
    start=time.perf_counter(); a=p.mu-k*p.se
    relax,rl=solve_portfolio(p,'box',lam,k,cap=hi,backend='scipy')
    relaxation_bound=rl['objective']+rl['gap_bound']
    order=np.argsort(-relax,kind='stable')
    warm=max((support_qp(p,lam,k,order[:q],lo,hi) for q in counts),key=lambda v:v[1])
    w,reported=warm[:2]; y=(w>1e-8).astype(float); bound=relaxation_bound; nodes=0; iterations=0
    if backend=='gurobi':
        with gp.Model(env=env) as model:
            model.Params.OutputFlag=0; model.Params.Threads=1; model.Params.NonConvex=0
            model.Params.NumericFocus=2; model.Params.FeasibilityTol=1e-9; model.Params.IntFeasTol=1e-9
            model.Params.MIPGap=0.; model.Params.MIPGapAbs=100*INTEGER_TOL; model.Params.TimeLimit=time_limit
            x=model.addMVar(n,lb=0,ub=hi,name='weight'); s=model.addMVar(n,vtype=GRB.BINARY,name='selected')
            model.addConstr(x.sum()==1); model.addConstr(x>=lo*s); model.addConstr(x<=hi*s); model.addConstr(s.sum()<=m)
            x.Start=w; s.Start=y
            model.setObjective(100*(a@x-lam*(x@p.cov@x)),GRB.MAXIMIZE); model.optimize()
            if model.SolCount==0 or model.Status not in (GRB.OPTIMAL,GRB.TIME_LIMIT,GRB.SUBOPTIMAL):
                raise RuntimeError(f'Integer Gurobi status {model.Status}, solutions {model.SolCount}')
            w=x.X.copy(); y=s.X.copy(); reported=float(model.ObjVal/100)
            bound=min(float(model.ObjBound/100),relaxation_bound); nodes=float(model.NodeCount)
            status={GRB.OPTIMAL:'OPTIMAL',GRB.TIME_LIMIT:'TIME_LIMIT',GRB.SUBOPTIMAL:'SUBOPTIMAL'}[model.Status]
    elif backend=='scipy':
        # Concavity: each tangent is a global upper bound. The MILP master is an outer relaxation.
        dim=2*n+1; c=np.zeros(dim); c[-1]=-1
        lb=np.r_[np.zeros(2*n),-np.inf]; ub=np.r_[np.full(n,hi),np.ones(n),float(a.max())]
        integrality=np.r_[np.zeros(n),np.ones(n),0].astype(int)
        rows=[]; lows=[]; highs=[]
        def add(row,l,u): rows.append(row); lows.append(l); highs.append(u)
        row=np.zeros(dim); row[:n]=1; add(row,1,1)
        row=np.zeros(dim); row[n:2*n]=1; add(row,-np.inf,m)
        for i in range(n):
            row=np.zeros(dim); row[i]=1; row[n+i]=-hi; add(row,-np.inf,0)
            row=np.zeros(dim); row[i]=-1; row[n+i]=lo; add(row,-np.inf,0)
        def tangent(v):
            f,g=integer_utility(v,p,lam,k); add(np.r_[-g,np.zeros(n),1.],-np.inf,f-g@v)
        tangent(relax); tangent(w)
        for _ in range(25):
            remaining=time_limit-(time.perf_counter()-start)
            if remaining<=.05 or bound-reported<=INTEGER_TOL: break
            res=milp(c,integrality=integrality,bounds=Bounds(lb,ub),constraints=LinearConstraint(np.array(rows),lows,highs),
                     options={'time_limit':remaining,'mip_rel_gap':1e-7,'disp':False})
            iterations+=1; nodes+=int(getattr(res,'mip_node_count',0) or 0)
            dual=getattr(res,'mip_dual_bound',None)
            if dual is not None and np.isfinite(dual): bound=min(bound,-float(dual))
            if res.x is None: break
            ids=np.flatnonzero(res.x[n:2*n]>.5)
            if len(ids) not in counts: raise RuntimeError('MILP master invalid support')
            v,f,_=support_qp(p,lam,k,ids,lo,hi)
            if f>reported: w,reported=v,f; y=(w>1e-8).astype(float)
            tangent(res.x[:n]); tangent(v)
        status='OA certified' if bound-reported<=INTEGER_TOL else 'OA bounded incumbent'
    else: raise ValueError('Unknown integer solver')
    f,gap=verify_integer(w,y,p,lam,k,m,lo,hi,reported,bound)
    return w,{'backend':backend,'status':status,'objective':f,'upper_bound':max(f,bound),
              'absolute_gap':gap,'within_tolerance':gap<=INTEGER_TOL,'seconds':time.perf_counter()-start,
              'nodes':nodes,'oa_iterations':iterations,'selected':int(np.round(y).sum()),'max_weight':float(w.max()),
              'min_selected_weight':float(w[w>1e-7].min()),'nominal_return':float(p.mu@w),
              'worst_mean':float(a@w),'volatility':float(np.sqrt(w@p.cov@w))}


from decimal import Decimal, ROUND_HALF_UP

def allocate_capital(capital,weights):
    cash=Decimal(str(capital))
    if not cash.is_finite() or cash<0: raise ValueError('Capital must be finite and nonnegative')
    cents=int((cash*100).quantize(Decimal('1'),rounding=ROUND_HALF_UP)); w=pd.Series(weights,dtype=float)
    if not w.index.is_unique or not np.isfinite(w).all() or (w<-1e-8).any() or abs(w.sum()-1)>1e-7: raise ValueError('Invalid weights')
    w=w.clip(lower=0); w=w/w.sum(); exact=w.to_numpy()*cents; base=np.floor(exact).astype(np.int64); remaining=cents-int(base.sum()); order=np.argsort(-(exact-base),kind='stable'); base[order[:remaining]]+=1
    assert base.sum()==cents
    return pd.DataFrame({'Weight':w,'Allocation_USD':base/100},index=w.index).sort_values('Weight',ascending=False)

def historical_parameters(returns, month, years=5, lag=1):
    """Same estimation cutoff and information lag as notebook."""
    cut=pd.Period(month,'M').start_time
    if years<1 or lag<0 or returns.index.min()>cut-pd.DateOffset(years=years)+pd.Timedelta(days=7):
        raise ValueError('Incomplete estimation window')
    if cut>returns.index.max()+pd.Timedelta(days=7):
        raise ValueError('Decision month exceeds frozen sample')
    h=returns.loc[(returns.index>=cut-pd.DateOffset(years=years))&(returns.index<cut)]
    return estimate_parameters(h.iloc[:-lag] if lag else h)

def decision(p, kind, lam, k, cap, backend=None, m=None, lo=.02, time_limit=15.):
    """Serialize calls to the shared Gurobi environment and expose true solver status."""
    with LOCK:
        if kind=='equal':
            if cap<1/len(p.mu): raise ValueError('Infeasible cap')
            w=np.full(len(p.mu),1/len(p.mu))
            return w,{'backend':'rule','status':'Fixed equal weights','objective':nominal(w,p,lam),'gap_bound':0.}
        if m is not None:
            if kind not in {'nominal','box'}: raise ValueError('Integer policy supports nominal and box models only')
            return solve_cardinality(p,lam,k if kind=='box' else 0.,m,lo,cap,backend,time_limit)
        return solve_portfolio(p,kind,lam,k,cap,backend)
