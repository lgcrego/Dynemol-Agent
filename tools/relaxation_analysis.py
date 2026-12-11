"""Advisory thermal relaxation analysis; never changes MD parameters or convergence.

Inputs are time-centred, contiguous, equally spaced non-overlapping block means.
Inference is approximate: HAC slope errors account for short-range correlation,
but do not establish independent samples or guarantee future convergence.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import t as student_t


@dataclass(frozen=True)
class Settings:
    target: float = 300.0
    tolerance: float = 5.0
    trend_window_ps: float = 40.0
    short_window_ps: float = 20.0
    plateau_rate: float = 0.125  # K/ps; equivalence margin, independent of tolerance
    min_blocks: int = 8
    fast_rate: float = 1.0  # K/ps; descriptive, not a convergence threshold
    fit_window_ps: float = 80.0
    aicc_margin: float = 2.0
    tau_ratio_max: float = 2.0


def _hac(X, residual):
    n, p = X.shape
    bread = np.linalg.pinv(X.T @ X)
    z = X * residual[:, None]
    meat = z.T @ z
    lag = min(n-2, max(1, int(4*(n/100)**(2/9))))
    for k in range(1, lag+1):
        cross = z[k:].T @ z[:-k]
        meat += (1-k/(lag+1))*(cross+cross.T)
    return (n/(n-p))*bread @ meat @ bread


def _slope(t, y):
    X = np.column_stack((np.ones(len(t)), t-t.mean()))
    b = np.linalg.lstsq(X,y,rcond=None)[0]
    cov = _hac(X,y-X@b)
    se = np.sqrt(max(0.,cov[1,1]))
    q = student_t.ppf(.975,len(t)-2)
    return float(b[1]), float(b[1]-q*se), float(b[1]+q*se)


def _aicc(r,k):
    # k includes residual variance; Gaussian working likelihood only.
    n=len(r)
    if n <= k+1: return float('inf')
    rss=max(float(r@r), n*1e-20)
    return n*np.log(rss/n)+2*k+2*k*(k+1)/(n-k-1)


def _models(t,y):
    x=t-t[0]; n=len(x); span=x[-1]; dt=np.median(np.diff(t))
    X=np.column_stack((np.ones(n),x)); b=np.linalg.lstsq(X,y,rcond=None)[0]
    constant=y-y.mean(); linear=y-X@b
    # Fixed bath asymptote; signed amplitude. Bound tau to avoid effectively
    # unidentifiable constant models and unresolved fast relaxation.
    lo,hi=np.log(dt/2),np.log(100*span)
    def at(logtau):
        tau=np.exp(logtau); e=np.exp(-x/tau); a=(y@e)/(e@e); r=y-a*e
        return r@r,a,r
    opt=minimize_scalar(lambda v: at(v)[0],bounds=(lo,hi),method='bounded',options={'xatol':1e-12})
    tau=float(np.exp(opt.x)); _,a,r=at(opt.x)
    e=np.exp(-x/tau); J=np.column_stack((e,a*e*x/tau))
    cov=_hac(J,r); se=float(np.sqrt(max(0.,cov[1,1])))
    q=student_t.ppf(.975,n-2)
    scores={'constant':float(_aicc(constant,2)), 'linear':float(_aicc(linear,3)), 'exponential':float(_aicc(r,3))}
    lag1=float(np.corrcoef(r[:-1],r[1:])[0,1]) if np.sqrt(np.mean(r*r))>1e-6 and np.std(r[:-1])*np.std(r[1:])>1e-16 else 0.
    valid=bool(opt.success and lo+.05<opt.x<hi-.05 and q*se<np.log(2) and abs(lag1)<.7)
    return {'aicc':scores,'best_model':min(scores,key=scores.get),'tau_candidate_ps':tau,
            'amplitude_K':float(a),'log_tau_se':se,'residual_lag1':lag1,'identifiable':valid,
            'tau_ci_approx_ps':[float(tau*np.exp(-min(700,q*se))),float(tau*np.exp(min(700,q*se)))] if q*se<10 else None}


def analyze(times, temperatures, settings=Settings()):
    """Return advisory dict. Windows are causal; no future observations used."""
    t=np.asarray(times,dtype=float); y=np.asarray(temperatures,dtype=float)-settings.target
    if t.ndim!=1 or y.shape!=t.shape or not np.all(np.isfinite(t)) or not np.all(np.isfinite(y)):
        raise ValueError('Expected finite 1-D paired block means')
    out={'classification':'undetermined','reason':'insufficient history','tau_ps':None,'remaining_ps':None}
    if len(t)<2: return out
    d=np.diff(t); dt=float(np.median(d))
    if dt<=0 or not np.allclose(d,dt,rtol=1e-5,atol=1e-6): raise ValueError('Blocks must be contiguous and equally spaced')
    def tail(window): return t>=t[-1]-window+dt-1e-7
    recent=tail(settings.short_window_ps); long=tail(settings.trend_window_ps)
    level=float(y[recent].mean()); out['recent_error_K']=level
    if recent.sum()<5 or recent.sum()*dt < settings.short_window_ps*.95: return out
    if abs(level)<=settings.tolerance:
        out.update(classification='near_target',reason='recent mean within temperature band; not a convergence decision'); return out
    if long.sum()<settings.min_blocks or long.sum()*dt < settings.trend_window_ps*.95: return out
    sign=np.sign(level)
    if np.any(sign*y[long]<=0):
        out['reason']='target crossing in trend window'; return out
    sl,low,high=_slope(t[long],sign*y[long]); ss,slo,shi=_slope(t[recent],sign*y[recent])
    out.update(error_rate_K_ps=sl,rate_ci_approx=[low,high],short_rate_K_ps=ss,short_rate_ci_approx=[slo,shi])
    # Require no statistically resolved reversal in the recent window.
    # A plateau requires positive evidence of equivalence, not merely p>0.05.
    margin=settings.plateau_rate
    if low>=-margin and high<=margin and slo<=0<=shi:
        label='stagnating'
    elif high<0 and slo<=0:
        label='approaching' if shi<0 and ss<=-settings.fast_rate else 'slowly_approaching'
    elif low>0 and shi>=0:
        label='departing'
    elif shi<0 and low<=0:
        label='slowly_approaching'  # renewed progress, not yet resolved over long window
    else: label='undetermined'
    out.update(classification=label,reason='two-window signed imbalance trend')
    if label=='slowly_approaching' and high>=0:
        out['reason']='recent approach resolved; long-window trend still inconclusive'
    # Model selection is independent of trend classification. Same observations
    # for all three models; exponential only accepted for supported approach.
    wide=tail(settings.fit_window_ps)
    if wide.sum()<settings.min_blocks: return out
    m=_models(t[wide],y[wide]); m2=_models(t[long],y[long]); out['fit']=m; out['recent_fit']=m2
    def supported(f):
        a=f['aicc']; return (f['identifiable'] and f['amplitude_K']*sign>0 and
             a['exponential']+settings.aicc_margin<=min(a['linear'],a['constant']))
    ratio=max(m['tau_candidate_ps'],m2['tau_candidate_ps'])/min(m['tau_candidate_ps'],m2['tau_candidate_ps'])
    out['tau_window_ratio']=ratio
    out['tau_status']='candidate_only'
    out['tau_rejection_reasons']=[]
    if not supported(m): out['tau_rejection_reasons'].append('wide-window fit fails model or residual checks')
    if not supported(m2): out['tau_rejection_reasons'].append('recent fit fails model or residual checks')
    if wide.sum()<=long.sum(): out['tau_rejection_reasons'].append('two distinct fitting windows not available')
    if ratio>settings.tau_ratio_max: out['tau_rejection_reasons'].append('window-dependent timescale')
    if label not in ('approaching','slowly_approaching'): out['tau_rejection_reasons'].append('approach not resolved')
    if not np.all(sign*y[wide]>0): out['tau_rejection_reasons'].append('target crossing')
    # Require two distinct windows and consistent, positively identified tau.
    if (label in ('approaching','slowly_approaching') and wide.sum()>long.sum() and
        np.all(sign*y[wide]>0) and supported(m) and supported(m2) and ratio<=settings.tau_ratio_max):
        tau=m2['tau_candidate_ps']; out['tau_ps']=tau; out['tau_status']='supported_advisory'
        out['remaining_ps']=float(tau*np.log(abs(level)/settings.tolerance))
    return out


def history_blocks(records, observable='temperature_internal_K'):
    """Extract same-width contiguous blocks from one unchanged regime.

    Uses entire-stage means, not overlapping assessment windows. Coarsens
    integral groups of shorter blocks to the largest width. Groups are anchored at the start of the contiguous regime. An incomplete
    trailing group is withheld, never split or interpolated. Gaps reset history.
    """
    blocks=[]; signatures=[]
    for r in sorted(records,key=lambda v:v['start_time_ps']):
        if r.get('status')!='completed' or not r.get('simulation_validated',False): continue
        s=r['analysis']; nuclear=s['series']['nuclear']; b=nuclear['statistics'][observable]['blocks']
        if not b or nuclear['samples']%len(b): raise ValueError('Unequal stage blocks; raw samples required')
        if s.get('block_scope')!='entire_stage': raise ValueError('Unsupported block scope')
        start=float(r['start_time_ps']); width=float(r['duration_ps'])/len(b)
        card=r.get('effective_card',''); import re
        sig=(r.get('dt_fs'), tuple((key, re.search(r'^\s*'+key+r'\s*=\s*([^\n!]+)',card,re.M).group(1).strip() if re.search(r'^\s*'+key+r'\s*=\s*([^\n!]+)',card,re.M) else None) for key in ('thermostat','temperature','pressure','thermal_relaxation_time','pressure_relaxation_time')))
        if signatures and sig!=signatures[-1]: blocks=[]
        signatures.append(sig)
        for i,(_,v) in enumerate(b): blocks.append((start+i*width,start+(i+1)*width,float(v)))
    if not blocks: return [],[]
    # Keep only the contiguous suffix after a genuine gap.
    first=0
    for i in range(1,len(blocks)):
        if abs(blocks[i][0]-blocks[i-1][1])>1e-6: first=i
    blocks=blocks[first:]
    width=max(b-a for a,b,_ in blocks)
    result=[]; acc=0.; length=0.; start=blocks[0][0]
    for a,b,v in blocks:
        if length+b-a>width+1e-6:
            # A coarse source block crosses the grouping grid. Cannot split
            # its mean; restart at this exact boundary instead.
            result=[]; acc=length=0.; start=a
        acc+=(b-a)*v; length+=b-a
        if abs(length-width)<1e-6:
            result.append((start+width/2,acc/width))
            start=b; acc=length=0.
    return [p[0] for p in result],[p[1] for p in result]
