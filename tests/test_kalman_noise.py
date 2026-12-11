import numpy as np
from tools.kalman_noise import characterize


def main():
    rng = np.random.default_rng(42)
    t = np.arange(10000)*0.02
    e = rng.normal(size=(len(t),2))
    z = e + t[:,None]*np.array([2.,-3.])
    r = characterize(t,z,tail_fraction=1)
    assert np.allclose(r['slope'],[2,-3],atol=.01)
    assert np.allclose(r['std'],1,atol=.05)
    assert np.allclose(r['covariance'],np.eye(2),atol=.05)
    print('linear_trend_and_white_noise: PASS')
    for i in range(1,len(e)):
        e[i] += .9*e[i-1]
    r = characterize(t,e,tail_fraction=1)
    assert np.all(r['tau_ps'] > .1)
    assert np.all(np.diag(r['blocks'][-1]['covariance']) < np.diag(r['covariance']))
    print('correlated_noise_and_block_averaging: PASS')
    try:
        characterize(t**2,e)
    except ValueError:
        print('irregular_sampling_rejected: PASS')
    else:
        raise AssertionError('Irregular grid accepted')

if __name__ == '__main__':
    main()
