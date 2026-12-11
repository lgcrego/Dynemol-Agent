"""Offline energy/temperature comparison of the four ACN reference runs.
Assumes nuclear_dyn.dat columns: step, COM K, total kinetic eV, potential eV,
total eV (energies for the entire system). No Kalman filtering.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import numpy as np

KB=1.3806488e-23/1.6021766339e-19
NAMES = (
    'A_NVE',
    'B_NVT_all_atomic',
    'C_NVT_com_only',
    'D_NPT_all_atomic',
    'E_NPT_com_only',
)
FIXED_VOLUME_RUNS=frozenset(('A_NVE','B_NVT_all_atomic','C_NVT_com_only'))
WINDOWS=(.02,.1,.5,1.,5.,10.,20.)
PAIRS=(('K','U'),('K_int','U'),('T_com','T_int'))


def corr(x,y):
    if len(x)<2 or np.std(x)==0 or np.std(y)==0:
        return None
    return float(np.corrcoef(x,y)[0,1])


def load(run):
    from .continuation import _read_card, _real, read_final_frame
    card=_read_card(run/'card.inpt')
    dt=1000*(_real(card['t_f'])-_real(card.get('t_i','0')))/int(card['n_t'])
    step=int(card['mm_log_step']); end=int(card['n_t'])
    a=np.loadtxt(run/'ancillary.trunk/nuclear_dyn.dat',ndmin=2)
    if a.shape[1]!=5 or not np.isfinite(a).all() or not np.array_equal(a[:,0],np.arange(step,end+1,step)):
        raise ValueError(f'{run}: incomplete or unexpected nuclear data grid')
    s,T,K,U,E=a.T
    if np.max(np.abs(K+U-E))>3e-5:
        raise ValueError(f'{run}: energy columns inconsistent')
    kc=150*KB*T; ki=K-kc
    if np.any(T<0) or np.any(ki<0):
        raise ValueError(f'{run}: nonphysical reconstructed temperature; verify units')
    initial=[l for l in (run/'input.pdb').read_text().splitlines() if l.startswith('CRYST1')]
    final=read_final_frame(run/'frames.pdb')
    if len(initial)!=1 or abs(final.time_ps-_real(card['t_f']))>1e-6:
        raise ValueError(f'{run}: missing initial cell or incomplete final frame')
    def cell(l): return [float(l[i:j]) for i,j in ((6,15),(15,24),(24,33),(33,40),(40,47),(47,54))]
    box=cell(initial[0]); boxes=[]
    with (run/'frames.pdb').open() as f:
        for line in f:
            if line.startswith('CRYST1'): boxes.append(cell(line))
    if not boxes: raise ValueError('Missing trajectory cells')
    max_box_change=float(np.max(np.abs(np.asarray(boxes)-box)))
    if run.name in FIXED_VOLUME_RUNS and max_box_change>1e-8:
        raise ValueError(f'{run}: cell changed in fixed-volume run')
    return s*dt/1000,dt*step/1000,dict(T_com=T,T_int=ki/(750*KB),K=K,K_com=kc,K_int=ki,U=U,E=E),max_box_change


def lagcorr(x,y,n):
    # Global mean subtraction and overlap normalization; positive lag means x leads y.
    x=x-x.mean(); y=y-y.mean(); denom=x.std()*y.std()
    return np.array([np.mean(x[:len(x)-k]*y[k:])/denom if denom else np.nan for k in range(n+1)])


def analyze(root,start=0.,max_lag=5.,output=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root); out=Path(output) if output else root/'analysis'
    loaded={name:load(root/name) for name in NAMES}
    summary={}; rows=[]; traces={}; curves={}
    for name,(t,dt,d,boxchange) in loaded.items():
        mask=t>start+1e-9; t=t[mask]; d={k:v[mask] for k,v in d.items()}
        if len(t)<3: raise ValueError('Too few observations after start')
        traces[name]=(t,d); E=d['E']; slope=float(np.polyfit(t-t.mean(),E,1)[0])
        summary[name]={'samples':len(t),'first_ps':float(t[0]),'last_ps':float(t[-1]),'sampling_ps':dt,
            'max_cell_field_change':boxchange,'energy_range_eV':float(np.ptp(E)),
            'energy_sd_eV':float(E.std(ddof=1)), 'energy_slope_eV_per_ps':slope,
            'statistics':{k:{'mean':float(v.mean()),'sd':float(v.std(ddof=1))} for k,v in d.items()}}
        for w in WINDOWS:
            n=round(w/dt)
            if n<1 or not np.isclose(n*dt,w): continue
            m=len(t)//n
            if m<2: continue
            b={k:v[:m*n].reshape(m,n).mean(axis=1) for k,v in d.items()}
            for x,y in PAIRS:
                rows.append([name,w,m,x,y,corr(b[x],b[y]),float(np.cov(b[x],b[y],ddof=1)[0,1])])
        n=min(round(max_lag/dt),len(t)//4)
        lags=np.arange(-n,n+1)*dt
        curves[name]=(lags,{x+' / '+y:np.r_[lagcorr(d[y],d[x],n)[:0:-1],lagcorr(d[x],d[y],n)]
                           for x,y in (*PAIRS,('T_com','T_com'),('T_int','T_int'))})
    out.mkdir(parents=True,exist_ok=False)
    (out/'summary.json').write_text(json.dumps({'notes':'Global means removed, no detrending; descriptive correlations, not independent-sample inference. Energy units and COM reporting must be confirmed from pilot runs.', 'start_ps':start,'runs':summary},indent=2,allow_nan=False)+'\n')
    with (out/'block_correlations.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['run','window_ps','blocks','x','y','correlation','covariance']);w.writerows(rows)
    for name,(lags,cs) in curves.items():
        np.savetxt(out/f'{name}_lag_correlations.csv',np.column_stack([lags,*cs.values()]),delimiter=',',header='lag_ps,'+','.join(cs),comments='')
    for key in ('T_com','T_int','K','K_int','U','E'):
        fig,ax=plt.subplots(figsize=(11,4))
        for name,(t,d) in traces.items(): ax.plot(t,d[key],lw=.7,label=name)
        ax.set(xlabel='Time (ps)',ylabel=key+(' (K)' if key.startswith('T_') else ' (eV)'));ax.legend();fig.tight_layout();fig.savefig(out/f'{key}.png',dpi=150);plt.close(fig)
    for label in next(iter(curves.values()))[1]:
        fig,ax=plt.subplots(figsize=(8,4))
        for name,(lags,cs) in curves.items(): ax.plot(lags,cs[label],label=name)
        ax.axhline(0,color='0.5',lw=.6);ax.set(xlabel='Lag (ps)',ylabel=label+' correlation');ax.legend();fig.tight_layout();fig.savefig(out/(label.replace(' / ','_')+'_correlation.png'),dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for name in NAMES:
        for x,y in PAIRS[:2]:
            r=[r for r in rows if r[0]==name and r[3:5]==[x,y] and r[5] is not None]
            if r: ax.plot([a[1] for a in r],[a[5] for a in r],marker='o',label=f'{name}: {x},{y}')
    ax.set(xscale='log',xlabel='Block duration (ps)',ylabel='Pearson correlation',ylim=(-1.05,1.05));ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'block_correlations.png',dpi=150);plt.close(fig)
    print(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root');p.add_argument('--start',type=float,default=0.);p.add_argument('--max-lag',type=float,default=5.);p.add_argument('--output');a=p.parse_args()
    if not np.isfinite([a.start,a.max_lag]).all() or a.start<0 or a.max_lag<=0: p.error('Invalid analysis interval')
    analyze(a.root,a.start,a.max_lag,a.output)
