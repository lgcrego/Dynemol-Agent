"""Offline fluctuation diagnostics; not a calibrated Kalman noise model."""
import numpy as np


def characterize(time_ps, values, *, tail_fraction=0.5,
                 block_durations=(0.1, 0.5, 1.0)):
    """Analyze a uniformly sampled single stage after linear detrending.

    ACF integral uses positive lags up to the first nonpositive lag,
    capped at one quarter of the window. Units are ps.
    Block averages are nonoverlapping and use complete blocks only.
    """
    t, z = np.asarray(time_ps, float), np.asarray(values, float)
    if (t.ndim != 1 or z.ndim != 2 or len(t) != len(z)
            or not 0 < tail_fraction <= 1 or not np.isfinite(t).all()
            or not np.isfinite(z).all()):
        raise ValueError('Invalid observations or tail fraction')
    start = int(len(t)*(1-tail_fraction))
    t, z = t[start:], z[start:]
    n = len(t)
    if n < 20:
        raise ValueError('At least 20 tail samples required')
    dt = float(np.mean(np.diff(t)))
    if dt <= 0 or not np.allclose(np.diff(t), dt, rtol=1e-7, atol=1e-10):
        raise ValueError('Uniform increasing stage timestamps required')
    x = t-t.mean()
    slope = x @ z / (x @ x)
    residual = z-z.mean(axis=0)-x[:, None]*slope
    cov = np.atleast_2d(np.cov(residual, rowvar=False, ddof=2))
    sd = np.sqrt(np.diag(cov))
    if np.any(sd <= 0):
        raise ValueError('Zero residual variance')
    corr = cov / np.outer(sd, sd)
    maxlag = n//4
    acf = np.stack([np.correlate(r,r,'full')[n-1:n+maxlag] / (r@r)
                    for r in residual.T], axis=1)
    tau, truncated = [], []
    for a in acf.T:
        crossings = np.flatnonzero(a[1:] <= 0)
        end = int(crossings[0])+1 if crossings.size else len(a)
        tau.append(dt*(0.5+a[1:end].sum()))
        truncated.append(not bool(crossings.size))
    blocks = []
    for duration in block_durations:
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError('Invalid block duration')
        m = max(1, int(round(duration/dt)))
        nb = n//m
        if nb < 3:
            continue
        b = residual[-nb*m:].reshape(nb,m,z.shape[1]).mean(axis=1)
        blocks.append(dict(duration_ps=m*dt, count=nb,
                           covariance=np.atleast_2d(np.cov(b,rowvar=False,ddof=1)),
                           lag1_correlation=np.array([np.corrcoef(v[:-1],v[1:])[0,1]
                                                       for v in b.T])))
    return dict(samples=n, dt_ps=dt, mean=z.mean(axis=0), slope=slope,
                covariance=cov, correlation=corr, std=sd,
                acf=acf, lag_ps=np.arange(maxlag+1)*dt,
                tau_ps=np.array(tau), tau_truncated=truncated, blocks=blocks)


def main():
    import argparse
    from .kalman_analysis import load_observations
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('workdir')
    p.add_argument('--allow-archived-validation', action='store_true')
    args = p.parse_args()
    data = load_observations(args.workdir, allow_archived_validation=args.allow_archived_validation)
    for i in range(max(0,len(data.stage_names)-2),len(data.stage_names)):
        mask = data.stage_index == i
        r = characterize(data.time_ps[mask],data.values[mask])
        print('\n'+data.stage_names[i], 'tail samples:',r['samples'])
        print('Observable                         slope          std       tau(ps)')
        for j,name in enumerate(data.columns):
            flag = '*' if r['tau_truncated'][j] else ''
            print(f'{name:32s} {r["slope"][j]:12.5g} {r["std"][j]:12.5g} {r["tau_ps"][j]:12.5g}{flag}')
        print('Residual correlation matrix:\n',np.round(r['correlation'],3))
        for b in r['blocks']:
            print(f'Block {b["duration_ps"]:.3g} ps, n={b["count"]}:')
            print('  std:',np.sqrt(np.diag(b['covariance'])))
            print('  lag-1 correlation:',np.round(b['lag1_correlation'],3))
        print('* ACF integral truncated at maximum lag, if marked.')

if __name__ == '__main__':
    main()
