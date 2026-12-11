"""Synthetic regression tests. Run: python3 -m tests.test_kalman"""
import numpy as np
from tools.kalman import LocalTrendKalman


def main():
    # Exact linear trajectory, irregular intervals, uncertain initial slope.
    f = LocalTrendKalman(0., [2.], [0.], np.eye(2)*100., [0.], [[1e-6]])
    for t in np.cumsum(np.tile([.01, .03, .02], 100)):
        f.step(t, [2. + 3.*t])
    np.testing.assert_allclose(f.state, [2.+3.*t, 3.], atol=1e-6)
    print('irregular_linear_trend: PASS')

    # Compare stationary and declining temperatures with identical noise.
    rng = np.random.default_rng(42)
    times = np.arange(401)*.05
    truth = np.column_stack((np.full(len(times), 300.), 340.-2.*times))
    obs = truth + rng.normal(0., 4., truth.shape)
    def make():
        return LocalTrendKalman(times[0], obs[0], [0.,0.],
                                np.diag([16.,16.,25.,25.]),
                                [0.,0.], np.eye(2)*16.)
    f = make()
    levels = []
    for t,z in zip(times[1:],obs[1:]):
        result = f.step(t,z)
        levels.append(result['levels'])
        np.testing.assert_allclose(f.covariance, f.covariance.T, atol=1e-12)
        assert np.linalg.eigvalsh(f.covariance).min() >= -1e-12
    np.testing.assert_allclose(f.state[2:], [0.,-2.], atol=.2)
    assert np.sqrt(np.mean((np.array(levels)[100:]-truth[101:])**2)) < 1.5
    print('noisy_stationary_and_relaxing: PASS')
    print('covariance_symmetry_and_positivity: PASS')

    # Pause at segment boundary and resume from the retained posterior.
    g = make()
    for t,z in zip(times[1:201],obs[1:201]):
        g.step(t,z)
    g = LocalTrendKalman(g.time, g.state[:2], g.state[2:], g.covariance,
                         [0.,0.], np.eye(2)*16.)
    for t,z in zip(times[201:],obs[201:]):
        g.step(t,z)
    np.testing.assert_allclose(g.state, f.state, atol=1e-12)
    np.testing.assert_allclose(g.covariance, f.covariance, atol=1e-12)
    print('segment_restart_equivalence: PASS')

    # Nonzero process noise: learn a change in slope instead of fixing it.
    g = LocalTrendKalman(0., [0.], [0.], np.eye(2), [1.], [[.01]])
    for t in np.arange(1,401)*.05:
        g.step(t,[max(0.,t-10.)*2.])
    np.testing.assert_allclose(g.state, [20.,2.], atol=.01)
    print('changing_trend: PASS')

    old = g.state
    for t,z in [(g.time,[0.]),(g.time+1,[np.nan]),(g.time+1,[1.,2.])]:
        try:
            g.step(t,z)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid input accepted')
        np.testing.assert_array_equal(g.state, old)
    print('invalid_input_rejected: PASS')
    print('All Kalman tests passed.')


if __name__ == '__main__':
    main()
