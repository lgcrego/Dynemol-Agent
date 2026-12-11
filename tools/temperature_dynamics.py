"""Offline COM/internal temperature diagnostics for uniform-grid molecular NPT runs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

NAMES = ('temperature_com_K', 'temperature_internal_K')
WINDOWS = (0.5, 5., 10., 20., 50.)


def uniform_interval(t):
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all():
        raise ValueError('Need at least two finite timestamps')
    dt = float(np.median(np.diff(t)))
    if dt <= 0 or not np.allclose(np.diff(t), dt, rtol=1e-7, atol=1e-9):
        raise ValueError('Uniform sampling without gaps is required')
    return dt


def correlations(t, temperatures, max_lag_ps=20.):
    """Positive lag: COM(t) versus internal(t+lag). Global centering.

    Divide by N-lag and full-series standard deviations; large-lag
    estimates are noisy and are not bounded by one in finite samples.
    """
    dt = uniform_interval(t)
    z = np.asarray(temperatures, dtype=float)
    if z.shape != (len(t), 2) or not np.isfinite(z).all():
        raise ValueError('Invalid temperature samples')
    if not np.isfinite(max_lag_ps) or max_lag_ps <= 0:
        raise ValueError('Invalid maximum lag')
    z = z - z.mean(axis=0)
    sd = z.std(axis=0)
    if np.any(sd == 0):
        raise ValueError('Constant temperature series')
    z /= sd
    m = min(int(np.floor(max_lag_ps/dt + 1e-7)), len(t)//4)
    if m < 1:
        raise ValueError('Not enough samples for correlation analysis')
    acf = np.empty((m+1, 2)); cross = np.empty(2*m+1)
    for k in range(m+1):
        a, b = z[:len(z)-k], z[k:]
        acf[k] = np.mean(a*b, axis=0)
        cross[m+k] = np.mean(a[:,0]*b[:,1])
        cross[m-k] = np.mean(a[:,1]*b[:,0])
    return np.arange(m+1)*dt, acf, np.arange(-m,m+1)*dt, cross


def running_mean(t, values, window_ps):
    """Trailing full-window sample averages; no padding or partial windows."""
    dt = uniform_interval(t)
    y = np.asarray(values, dtype=float)
    n = int(round(window_ps/dt))
    if n < 1 or not np.isclose(n*dt, window_ps, rtol=0, atol=1e-8):
        raise ValueError('Window must be a positive multiple of sampling interval')
    if y.shape != (len(t),) or not np.isfinite(y).all():
        raise ValueError('Invalid running-mean values')
    if n > len(t):
        return np.array([]), np.array([])
    c = np.r_[0., np.cumsum(y)]
    return np.asarray(t)[n-1:], (c[n:]-c[:-n])/n


def first_crossing(lag, c, threshold):
    c = np.asarray(c, dtype=float)
    hits = np.flatnonzero(c <= threshold)
    if not len(hits):
        return None
    i = int(hits[0])
    if i == 0:
        return float(lag[0])
    return float(lag[i-1] + (lag[i]-lag[i-1])*(threshold-c[i-1])/(c[i]-c[i-1]))


def load_kalman(root, records):
    """Read stored complete block estimates, not a new filter calculation."""
    rows = []
    for r in records:
        path = root/r['relative_directory']/'kalman.csv'
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(newline='') as f:
            for row in csv.DictReader(f):
                if int(row['partial']) == 0:
                    if row['stage'] != r['stage']:
                        raise ValueError(f'Unexpected stage in {path}')
                    rows.append([float(row['time_ps']), float(row['available_ps']),
                                 *[float(row['observed_'+n]) for n in NAMES],
                                 *[float(row['estimated_'+n]) for n in NAMES]])
    a = np.asarray(rows, dtype=float)
    if a.ndim != 2 or a.shape[1] != 6 or not np.isfinite(a).all():
        raise ValueError('Invalid Kalman CSV data')
    uniform_interval(a[:,0]); uniform_interval(a[:,1])
    if np.any(a[:,1] < a[:,0]):
        raise ValueError('Invalid observation availability')
    return a


def analyze(t, z, out, max_lag_ps, kalman=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lag, acf, signed_lag, cross = correlations(t, z, max_lag_ps)
    delta = z[:,1]-z[:,0]
    summary = dict(samples=len(t), first_sample_ps=float(t[0]), last_sample_ps=float(t[-1]),
                   sampling_ps=uniform_interval(t), maximum_lag_ps=float(lag[-1]),
                   notes='Global mean removed, no detrending. Exploratory correlations; stationarity not assumed proven. Positive cross lag means COM leads internal.',
                   temperatures={}, running_means={})
    for i, name in enumerate((*NAMES, 'internal_minus_com_K')):
        y = z[:,i] if i<2 else delta
        summary['temperatures'][name] = dict(mean=float(y.mean()), sd=float(y.std(ddof=1)))
        if i<2:
            c = acf[:,i]
            summary['temperatures'][name].update(first_e_fold_ps=first_crossing(lag,c,np.exp(-1)),
                                                 first_zero_ps=first_crossing(lag,c,0.))
    k = int(np.argmax(np.abs(cross)))
    summary['cross_correlation'] = dict(zero_lag=float(cross[len(lag)-1]),
                                         largest_absolute_peak=float(cross[k]),
                                         peak_lag_ps=float(signed_lag[k]))
    np.savetxt(out/'autocorrelation.csv', np.column_stack((lag,acf)), delimiter=',',
               header='lag_ps,COM,internal', comments='')
    np.savetxt(out/'cross_correlation.csv', np.column_stack((signed_lag,cross)), delimiter=',',
               header='lag_ps,COM_internal', comments='')
    fig, ax = plt.subplots(figsize=(8,4), constrained_layout=True)
    ax.plot(lag,acf[:,0],label='COM'); ax.plot(lag,acf[:,1],label='Internal')
    ax.axhline(0,color='0.5',lw=.8); ax.axhline(np.exp(-1),color='0.5',ls=':')
    ax.set(xlabel='Lag (ps)',ylabel='Autocorrelation'); ax.legend(); ax.grid(alpha=.2)
    fig.savefig(out/'autocorrelation.png',dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4), constrained_layout=True)
    ax.plot(signed_lag,cross); ax.axhline(0,color='0.5',lw=.8); ax.axvline(0,color='0.5',ls=':')
    ax.set(xlabel='Lag (ps; positive = COM leads)',ylabel='COM–internal cross-correlation'); ax.grid(alpha=.2)
    fig.savefig(out/'cross_correlation.png',dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10,5), constrained_layout=True)
    ax.plot(t,delta,color='0.7',lw=.6,label='Raw difference')
    for w in WINDOWS:
        tt, yy = running_mean(t,delta,w)
        if len(yy):
            ax.plot(tt,yy,label=f'{w:g} ps')
            summary['running_means'][str(w)] = dict(last_difference_K=float(yy[-1]),
                                                     min_difference_K=float(yy.min()),max_difference_K=float(yy.max()))
    ax.axhline(0,color='0.3',ls=':'); ax.axhspan(-5,5,color='0.6',alpha=.12)
    ax.set(xlabel='Cumulative simulation time (ps)',ylabel='Internal − COM temperature (K)')
    ax.legend(ncol=3); ax.grid(alpha=.2)
    fig.savefig(out/'temperature_difference.png',dpi=180); plt.close(fig)
    if kalman is not None:
        fig, axes = plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
        for i, ax in enumerate(axes):
            obs = kalman[:,2+i] if i<2 else kalman[:,3]-kalman[:,2]
            est = kalman[:,4+i] if i<2 else kalman[:,5]-kalman[:,4]
            ax.plot(kalman[:,0],obs,color='0.65',lw=.8,label='Stored block observation')
            ax.plot(kalman[:,0],est,label='Stored Kalman estimate')
            for w in (5.,20.):
                try:
                    tt, yy = running_mean(kalman[:,1],obs,w)
                except ValueError:
                    continue
                if len(yy): ax.plot(tt,yy,label=f'{w:g} ps trailing block mean')
            ax.axhline(300 if i<2 else 0,color='0.4',ls=':'); ax.grid(alpha=.2)
            ax.set_ylabel(('COM (K)','Internal (K)','Internal − COM (K)')[i]); ax.legend(fontsize=8,ncol=2)
        axes[-1].set_xlabel('Cumulative time (ps; estimates at centroids, means at availability)')
        fig.savefig(out/'kalman_comparison.png',dpi=180); plt.close(fig)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    return summary


def main():
    from .kalman_analysis import load_observations
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('workdir',type=Path); p.add_argument('--output',type=Path)
    p.add_argument('--start',type=float,help='First cumulative sample time (ps)')
    p.add_argument('--max-lag',type=float,default=20.)
    p.add_argument('--compare-kalman',action='store_true')
    a = p.parse_args()
    root = a.workdir.resolve()
    records = json.loads((root/'workflow_history.json').read_text())
    data = load_observations(root,initial_time_ps=float(records[0]['start_time_ps']))
    t = data.time_ps; z = data.values[:,[data.columns.index(n) for n in NAMES]]
    if a.start is not None:
        keep = t>=a.start-1e-9; t,z=t[keep],z[keep]
    uniform_interval(t)
    k = load_kalman(root,records) if a.compare_kalman else None
    if k is not None and a.start is not None:
        k=k[k[:,0]>=a.start-1e-9]; uniform_interval(k[:,0])
    out = a.output or root/'temperature_dynamics'
    out.mkdir(parents=True,exist_ok=False)
    summary = analyze(t,z,out,a.max_lag,k)
    print(json.dumps(summary,indent=2,allow_nan=False)); print('Saved:',out)


if __name__=='__main__':
    main()
