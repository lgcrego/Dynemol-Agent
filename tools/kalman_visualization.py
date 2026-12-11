"""Optional offline plots of completed adaptive Kalman replays (NumPy, Matplotlib).

No MD execution, filtering, or modification of replay data. Bands are model SDs,
not calibrated confidence intervals. Time is the observation centroid, not availability.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

LABELS = {'temperature_com_K':'COM temperature (K)',
          'temperature_internal_K':'Internal temperature (K)',
          'density_g_cm3':'Density (g/cm³)', 'pressure_atm':'Pressure (atm)',
          'potential_eV_per_molecule':'Potential energy (eV/molecule)'}


def read_csv(path):
    with Path(path).open(newline='') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = reader.fieldnames
    if not rows or not fields or len(set(fields)) != len(fields):
        raise ValueError(f'{path}: empty CSV or duplicate columns')
    result = {k: np.array([r[k] for r in rows], dtype=str if k == 'stage' else float)
              for k in fields}
    t, a = result['time_ps'], result['available_ps']
    if not np.isfinite(t).all() or not np.isfinite(a).all() or np.any(np.diff(t)<=0) or np.any(np.diff(a)<=0) or np.any(a<t-1e-9):
        raise ValueError(f'{path}: invalid observation times')
    return result


def load_pair(root, averaging=0., L=5.):
    root = Path(root)
    if not np.isfinite([averaging,L]).all() or averaging<0 or L<=0:
        raise ValueError('Invalid averaging or L')
    suffix = f'avg_{averaging:g}ps_L_{L:g}ps'
    fixed = read_csv(root/f'fixed_{suffix}.csv')
    adaptive = read_csv(root/f'adaptive_{suffix}.csv')
    noise = read_csv(root/f'adaptive_{suffix}_noise.csv')
    cols = tuple(json.loads((root/'summary.json').read_text())['columns'])
    if not cols or len(set(cols)) != len(cols):
        raise ValueError('Invalid observable list')
    for k in ('time_ps','available_ps','stage','samples','partial', *('observed_'+c for c in cols)):
        if not np.array_equal(fixed[k],adaptive[k]):
            raise ValueError(f'Mismatched fixed/adaptive {k}')
    for k in ('time_ps','available_ps'):
        if not np.array_equal(adaptive[k],noise[k]):
            raise ValueError(f'Mismatched noise {k}')
    for c in cols:
        for d in (fixed,adaptive):
            for p in ('observed','estimated','rate_per_ps','level_sd','rate_sd_per_ps'):
                v=d[f'{p}_{c}']
                if not np.isfinite(v).all() or (p in ('level_sd','rate_sd_per_ps') and np.any(v<0)):
                    raise ValueError(f'Invalid {p}_{c}')
        for p in ('q_used','q_next','score'):
            v=noise[f'{p}_{c}']
            if not np.isfinite(v).all() or np.any(v<0) or (p!='score' and np.any(v==0)):
                raise ValueError(f'Invalid {p}_{c}')
    return cols,fixed,adaptive,noise


def load_segments(root):
    """Read stored estimates for the completed validated adaptive prefix."""
    root=Path(root).resolve()
    history=json.loads((root/'workflow_history.json').read_text())
    config=json.loads((root/'adaptive_config.json').read_text())
    checkpoint=json.loads((root/'seed_checkpoint.json').read_text())
    averaging,L=float(checkpoint['averaging_ps']),float(checkpoint['L_ps'])
    cols=tuple(LABELS)
    parts,noise,boundaries=[],[],[]
    end=float(config['initial_time_ps'])
    for r in history:
        if r['status']!='completed':
            if any(x['status']=='completed' for x in history[len(boundaries)+1:]):
                raise ValueError('Completed stage after incomplete stage')
            break
        if r.get('simulation_validated') is not True:
            raise ValueError('Unvalidated completed stage')
        start=float(r['start_time_ps']); stop=float(r['cumulative_time_ps'])
        if not np.isclose(start,end,rtol=0,atol=1e-9) or stop<=start or not np.isclose(stop,start+float(r['duration_ps']),rtol=0,atol=1e-9):
            raise ValueError('Noncontiguous stage timing')
        path=(root/r['relative_directory']).resolve()
        if not path.is_relative_to(root) or path==root: raise ValueError('Invalid stage path')
        d=read_csv(path/'kalman.csv')
        if not np.all(d['stage']==r['stage']) or np.any(d['time_ps']<start-1e-9) or np.any(d['available_ps']>stop+1e-9) or not np.isclose(d['available_ps'][-1],stop,rtol=0,atol=1e-9):
            raise ValueError('Invalid stage CSV timing or label')
        if parts and (d['time_ps'][0]<=parts[-1]['time_ps'][-1] or d['available_ps'][0]<=parts[-1]['available_ps'][-1]):
            raise ValueError('Overlapping stages')
        for c in cols:
            for k in ('observed','estimated','rate_per_ps','level_sd','rate_sd_per_ps'):
                v=d[f'{k}_{c}']
                if not np.isfinite(v).all() or (k in ('level_sd','rate_sd_per_ps') and np.any(v<0)):
                    raise ValueError(f'Invalid {k}_{c}')
            if np.isinf(d['whitened_innovation_'+c]).any(): raise ValueError('Infinite innovation')
        if np.isinf(d['nis']).any() or np.any(d['nis']<0): raise ValueError('Invalid NIS')
        parts.append(d); boundaries.append((start,stop,r['stage'])); end=stop
        npth=path/'kalman_noise.csv'
        if npth.exists():
            nd=read_csv(npth)
            for k in ('time_ps','available_ps'):
                if not np.array_equal(d[k],nd[k]): raise ValueError('Noise timing mismatch')
            for c in cols:
                for k in ('q_used','q_next','score'):
                    v=nd[f'{k}_{c}']
                    if not np.isfinite(v).all() or np.any(v<0) or (k!='score' and np.any(v==0)):
                        raise ValueError(f'Invalid noise diagnostic {k}_{c}')
            noise.append(nd)
    if not parts: raise ValueError('No completed stages')
    if len(noise) not in (0,len(parts)): raise ValueError('Incomplete noise diagnostic files')
    def join(items):
        if any(set(x)!=set(items[0]) for x in items): raise ValueError('CSV schemas differ')
        return {k:np.concatenate([x[k] for x in items]) for k in items[0]}
    return cols,join(parts),join(noise) if noise else None,boundaries,averaging,L


def generate_figures(workdir, *, averaging=0., L=5., output=None, replay_dir=None,
                     file_format='png', dpi=150, segmented=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(workdir)
    replay=Path(replay_dir) if replay_dir else root/'kalman_adaptive'
    if segmented:
        if replay_dir is not None: raise ValueError('Replay directory incompatible with segmented mode')
        cols,a,n,boundaries,averaging,L=load_segments(root)
        f=raw=None
        out=Path(output) if output else root/'kalman_figures'
    else:
        cols,f,a,n=load_pair(replay,averaging,L)
        history=json.loads((root/'workflow_history.json').read_text())
        boundaries=[(float(r['start_time_ps']),float(r['planned_end_time_ps']),r['stage']) for r in history]
        if list(dict.fromkeys(a['stage'])) != [s for _,_,s in boundaries]:
            raise ValueError('Replay stages do not match workflow history')
        for start,end,s in boundaries:
            mask=a['stage']==s
            if np.any(a['time_ps'][mask]<start-1e-9) or np.any(a['available_ps'][mask]>end+1e-9):
                raise ValueError(f'Invalid stage timing: {s}')
        raw=None
        raw_path=replay/f'fixed_avg_0ps_L_{L:g}ps.csv'
        if averaging and raw_path.exists(): raw=read_csv(raw_path)
        out=Path(output) if output else replay/f'figures_avg_{averaging:g}ps_L_{L:g}ps'
    t=a['time_ps']
    if file_format not in ('png','pdf','svg') or dpi<=0:
        raise ValueError('Invalid output format or dpi')
    out.mkdir(parents=True,exist_ok=False)
    paths=[]
    def setup(title, labels):
        fig, axes=plt.subplots(len(labels),1,sharex=True,figsize=(12,2.35*len(labels)+1.2),squeeze=False)
        axes=axes[:,0]
        fig.suptitle(title+f' | averaging={averaging:g} ps, L={L:g} ps')
        for ax,label in zip(axes,labels):
            ax.set_ylabel(label,fontsize=9)
            ax.grid(alpha=.18)
            for j,(start,end,s) in enumerate(boundaries):
                if j%2==0: ax.axvspan(start,end,color='0.9',alpha=.4,zorder=0)
                if j: ax.axvline(start,color='0.5',lw=.7,ls=':')
            ax.set_xlim(boundaries[0][0],boundaries[-1][1])
        axes[0].set_title('Stage boundaries (numbers denote workflow stages)',fontsize=9)
        for j,(start,end,s) in enumerate(boundaries):
            axes[0].text((start+end)/2,1.01,str(j+1),transform=axes[0].get_xaxis_transform(),ha='center',fontsize=8) if end-start>2 else None
        axes[-1].set_xlabel('Cumulative simulation time (ps; block centroid)')
        return fig,axes
    def save(fig,name):
        path=out/f'{name}.{file_format}'
        fig.tight_layout(rect=(0,0,1,.96)); fig.savefig(path,dpi=dpi); plt.close(fig); paths.append(path)
    def line(ax,d,key,**kw):
        if d is None: return
        if segmented:
            ax.plot(d['time_ps'],d[key],**kw)
            return
        # No line across changed thermostat/barostat stages.
        for j,(_,_,s) in enumerate(boundaries):
            mask=d['stage']==s
            ax.plot(d['time_ps'][mask],d[key][mask],**{**kw,'label':kw.get('label') if j==0 else None})
    labels=[LABELS.get(c,c) for c in cols]
    for logarithmic in (False,True):
        selected=[c for c in cols if c.startswith('temperature_')] if logarithmic else list(cols)
        if not selected: continue
        fig,axes=setup('Observed and estimated levels'+(' (log scale)' if logarithmic else ''),[LABELS.get(c,c) for c in selected])
        for ax,c in zip(axes,selected):
            if raw is not None: line(ax,raw,'observed_'+c,color='0.75',lw=.5,label='Raw MD')
            line(ax,a,'observed_'+c,color='0.45',lw=.7,alpha=.7,label='Block observations' if averaging else 'MD observations')
            line(ax,f,'estimated_'+c,color='tab:orange',lw=1.1,label='Fixed Q')
            line(ax,a,'estimated_'+c,color='tab:blue',lw=1.2,label='Adaptive Q')
            if logarithmic:
                # symlog retains negative, unphysical estimates instead of hiding them.
                ax.set_yscale('symlog',linthresh=10)
                ax.axhline(0,color='0.4',lw=.6)
            ax.legend(fontsize=8,loc='best')
        save(fig,'temperature_symlog' if logarithmic else 'levels')
    for prefix,title,name in [('rate_per_ps','Estimated derivatives','rates'),('level_sd','Model level standard deviations','level_sd'),('rate_sd_per_ps','Model derivative standard deviations','rate_sd')]:
        fig,axes=setup(title,[l+(' / ps' if prefix!='level_sd' else '') for l in labels])
        for ax,c in zip(axes,cols):
            line(ax,f,prefix+'_'+c,color='tab:orange',lw=1,label='Fixed Q')
            line(ax,a,prefix+'_'+c,color='tab:blue',lw=1,label='Adaptive Q')
            if prefix=='rate_per_ps': ax.axhline(0,color='0.5',lw=.6)
            ax.legend(fontsize=8)
        save(fig,name)
    if n is not None:
        fig,axes=setup('Adaptive process noise multipliers',[c+' (dimensionless)' for c in cols])
        for ax,c in zip(axes,cols):
            ax.plot(t,n['q_used_'+c]/(3/L**3),label='Used',lw=1)
            ax.plot(t,n['q_next_'+c]/(3/L**3),label='Next',lw=.8,ls='--')
            ax.set_yscale('log'); ax.axhline(1,color='0.5',ls=':'); ax.legend(fontsize=8)
        save(fig,'noise_multipliers')
        fig,axes=setup('Adaptive marginal innovation EMA scores',[c+' (dimensionless)' for c in cols])
        for ax,c in zip(axes,cols):
            ax.plot(t,n['score_'+c],lw=1); ax.axhline(1,color='0.5',ls=':'); ax.set_yscale('symlog',linthresh=.1)
        save(fig,'innovation_scores')
    if segmented:
        fig,axes=setup('Stored whitened innovations',[c+' (dimensionless)' for c in cols])
        for ax,c in zip(axes,cols):
            line(ax,a,'whitened_innovation_'+c,lw=.8,color='tab:blue')
            ax.axhline(0,color='0.5',ls=':')
        save(fig,'whitened_innovations')
    fig,axes=setup('Normalized innovation squared',['NIS'])
    for d,color,label in [(f,'tab:orange','Fixed Q'),(a,'tab:blue','Adaptive Q')]:
        line(axes[0],d,'nis',color=color,lw=.8,label=label)
    axes[0].axhline(len(cols),color='0.5',ls=':',label='Model expectation')
    axes[0].set_yscale('symlog',linthresh=1); axes[0].legend(fontsize=8)
    save(fig,'nis')
    return paths


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('workdir'); p.add_argument('--averaging',type=float,default=0.)
    p.add_argument('--L',type=float,default=5.); p.add_argument('--output')
    p.add_argument('--segmented',action='store_true',help='Plot saved adaptive workflow segments, no replay'); p.add_argument('--replay-dir'); p.add_argument('--format',choices=['png','pdf','svg'],default='png'); p.add_argument('--dpi',type=int,default=150)
    a=p.parse_args()
    for path in generate_figures(a.workdir,averaging=a.averaging,L=a.L,output=a.output,replay_dir=a.replay_dir,file_format=a.format,dpi=a.dpi,segmented=a.segmented): print(path)

if __name__=='__main__': main()
