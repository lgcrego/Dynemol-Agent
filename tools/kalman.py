"""Sequential local-linear-trend Kalman filter; no MD or plotting dependencies.

State ordering: [levels, rates]. Time is in ps; callers choose observable units.
Process noise is continuous white acceleration with spectral densities q.
Observation covariance R describes fluctuations about the latent trend.
"""
import numpy as np


class LocalTrendKalman:
    def __init__(self, time, levels, rates, covariance, q, R):
        levels = np.asarray(levels, dtype=float)
        rates = np.asarray(rates, dtype=float)
        if levels.ndim != 1 or not levels.size or rates.shape != levels.shape:
            raise ValueError('levels and rates must be matching nonempty vectors')
        self.n = levels.size
        self._x = np.concatenate((levels, rates))
        self._time = float(time)
        self._q = np.asarray(q, dtype=float).copy()
        if (not np.isfinite(self._x).all() or not np.isfinite(self._time)
                or self._q.shape != (self.n,) or not np.isfinite(self._q).all()
                or np.any(self._q < 0)):
            raise ValueError('Invalid initial state, time, or process noise')
        self._P = self._covariance(covariance, 2*self.n, False)
        self._R = self._covariance(R, self.n, True)
        self._H = np.hstack((np.eye(self.n), np.zeros((self.n, self.n))))
        self._I = np.eye(2*self.n)

    @staticmethod
    def _covariance(value, n, positive):
        A = np.asarray(value, dtype=float)
        if A.shape != (n, n) or not np.isfinite(A).all():
            raise ValueError('Invalid covariance shape or values')
        if not np.allclose(A, A.T, rtol=1e-12, atol=1e-14):
            raise ValueError('Covariance must be symmetric')
        A = (A + A.T)/2
        if positive:
            try:
                np.linalg.cholesky(A)
            except np.linalg.LinAlgError as exc:
                raise ValueError('R must be positive definite') from exc
        else:
            eig = np.linalg.eigvalsh(A)
            if eig[0] < -1e-12 * max(1., eig[-1]):
                raise ValueError('Initial covariance must be positive semidefinite')
        return A

    @property
    def time(self):
        return self._time

    @property
    def state(self):
        return self._x.copy()

    @property
    def covariance(self):
        return self._P.copy()

    def step(self, time, observation):
        """Predict and update at a strictly later timestamp; return diagnostics.

        The initial state describes the estimate at the initial timestamp.
        Do not submit the initial observation again at that same time.
        """
        time = float(time)
        dt = time - self._time
        z = np.asarray(observation, dtype=float)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError('Timestamps must be finite and strictly increasing')
        if z.shape != (self.n,) or not np.isfinite(z).all():
            raise ValueError('Invalid observation')
        I = np.eye(self.n)
        D = np.diag(self._q)
        F = np.block([[I, dt*I], [np.zeros_like(I), I]])
        Q = np.block([[dt**3/3*D, dt**2/2*D],
                      [dt**2/2*D, dt*D]])
        xp = F @ self._x
        Pp = F @ self._P @ F.T + Q
        innovation = z - self._H @ xp
        PHt = Pp @ self._H.T
        S = self._H @ PHt + self._R
        S = (S + S.T)/2
        K = np.linalg.solve(S, PHt.T).T
        x = xp + K @ innovation
        A = self._I - K @ self._H
        P = A @ Pp @ A.T + K @ self._R @ K.T  # Joseph form
        P = (P + P.T)/2
        nis = float(innovation @ np.linalg.solve(S, innovation))
        if not np.isfinite(x).all() or not np.isfinite(P).all() or not np.isfinite(nis):
            raise FloatingPointError('Nonfinite Kalman update')
        self._x, self._P, self._time = x, P, time
        return dict(time=time, levels=x[:self.n].copy(), rates=x[self.n:].copy(),
                    covariance=P.copy(), innovation=innovation.copy(),
                    innovation_covariance=S.copy(), nis=nis)
