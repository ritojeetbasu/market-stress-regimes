"""Volatility models.

Each model is fitted on a training window and then run forward. ``predict`` may
be given data that extends past the training window, and the value it returns
for day t depends only on data up to and including day t.
"""

from __future__ import annotations

import warnings

import numpy as np
from hmmlearn.hmm import GaussianHMM
from scipy.optimize import brentq, minimize
from scipy.signal import lfilter
from scipy.stats import norm

EWMA_DECAY = 0.94


class RegimeModel:
    """Gaussian hidden Markov model of daily returns, optionally with the stress index.

    States are numbered by return variance, so 0 is always the calmest. hmmlearn
    does the fitting. Its ``predict_proba`` is not used for signals because it
    smooths with future data; ``filter`` is the causal version.
    """

    def __init__(self, n_states: int = 3):
        self.n_states = n_states

    def _scale(self, x: np.ndarray) -> np.ndarray:
        return (x - self.center) / self.spread

    def fit(self, x: np.ndarray) -> RegimeModel:
        self.center, self.spread = x.mean(axis=0), x.std(axis=0)
        z = self._scale(x)
        k = self.n_states

        # Deterministic start: split days by recent volatility.
        recent = np.convolve(z[:, 0] ** 2, np.ones(21) / 21)[: len(z)]
        group = np.minimum((np.argsort(np.argsort(recent)) * k) // len(z), k - 1)
        hmm = GaussianHMM(
            k, covariance_type="diag", n_iter=500, tol=1e-3, init_params="", params="stmc"
        )
        hmm.startprob_ = np.full(k, 1 / k)
        hmm.transmat_ = np.full((k, k), 0.02 / (k - 1)) + np.eye(k) * (0.98 - 0.02 / (k - 1))
        hmm.means_ = np.array([z[group == i].mean(axis=0) for i in range(k)])
        hmm.covars_ = np.array([z[group == i].var(axis=0) + 1e-3 for i in range(k)])
        hmm.fit(z)
        if not hmm.monitor_.converged:
            warnings.warn("regime model did not converge", RuntimeWarning, stacklevel=2)

        variances = np.array([np.diag(c) for c in hmm.covars_])
        order = np.argsort(variances[:, 0])
        self.start = hmm.startprob_[order]
        self.transition = hmm.transmat_[order][:, order]
        self.z_means, self.z_vars = hmm.means_[order], variances[order]
        self.return_means = self.z_means[:, 0] * self.spread[0] + self.center[0]
        self.return_vars = self.z_vars[:, 0] * self.spread[0] ** 2
        return self

    def filter(self, x: np.ndarray) -> np.ndarray:
        """P(state on day t | data up to day t)."""
        z = self._scale(x)[:, None, :]
        log_density = norm.logpdf(z, self.z_means, np.sqrt(self.z_vars)).sum(axis=2)
        density = np.exp(log_density - log_density.max(axis=1, keepdims=True))
        out = np.empty_like(density)
        prior = self.start
        for t, likelihood in enumerate(density):
            posterior = prior * likelihood
            out[t] = posterior / posterior.sum()
            prior = out[t] @ self.transition
        return out

    def variance_forecast(self, probs: np.ndarray, horizon: int) -> np.ndarray:
        """Mean daily squared return expected over the next ``horizon`` days."""
        second_moment = self.return_vars + self.return_means**2
        total, step = np.zeros(self.n_states), np.eye(self.n_states)
        for _ in range(horizon):
            step = step @ self.transition
            total += step @ second_moment
        return probs @ total / horizon

    def value_at_risk(self, probs: np.ndarray, level: float) -> np.ndarray:
        """Next-day VaR as a positive percent loss, from the mixture of state densities."""
        weights = probs @ self.transition
        sd = np.sqrt(self.return_vars)
        low, high = self.return_means.min() - 20 * sd.max(), self.return_means.max() + 20 * sd.max()
        return np.array(
            [
                -brentq(lambda q, w=w: w @ norm.cdf(q, self.return_means, sd) - level, low, high)
                for w in weights
            ]
        )


class Garch:
    """Zero-mean GARCH(1,1) with normal likelihood."""

    @staticmethod
    def _next_variance(params: np.ndarray, r: np.ndarray, start: float) -> np.ndarray:
        """Variance for day t+1 given returns through day t."""
        omega, alpha, beta = params
        return lfilter([1.0], [1.0, -beta], omega + alpha * r**2, zi=[beta * start])[0]

    def fit(self, r: np.ndarray) -> Garch:
        self.start = float(np.mean(r**2))

        def loss(p: np.ndarray) -> float:
            if p[1] + p[2] >= 0.9999:
                return 1e10
            h = np.r_[self.start, self._next_variance(p, r, self.start)[:-1]]
            return float(np.mean(np.log(h) + r**2 / h))

        guesses = [(0.02, 0.10, 0.88), (0.05, 0.05, 0.90), (0.05, 0.15, 0.80)]
        bounds = [(1e-6, None), (1e-6, 1), (1e-6, 1)]
        fits = [minimize(loss, g, bounds=bounds, method="Nelder-Mead") for g in guesses]
        self.params = min(fits, key=lambda f: f.fun).x
        return self

    def variance_forecast(self, r: np.ndarray, horizon: int) -> np.ndarray:
        omega, alpha, beta = self.params
        persistence = alpha + beta
        long_run = omega / (1 - persistence)
        first = self._next_variance(self.params, r, self.start)
        weight = np.mean(persistence ** np.arange(horizon))
        return long_run + weight * (first - long_run)


class Har:
    """Regression of future variance on daily, weekly and monthly variance (HAR).

    Extra columns, such as the stress index, can be appended to the regressors.
    """

    @staticmethod
    def design(r: np.ndarray, extra: np.ndarray | None = None) -> np.ndarray:
        columns = [np.ones(len(r))] + [trailing_mean(r**2, n) for n in (1, 5, 21)]
        return np.column_stack(columns if extra is None else [*columns, extra])

    def fit(self, design: np.ndarray, target: np.ndarray) -> Har:
        ok = np.isfinite(design).all(axis=1) & np.isfinite(target)
        self.coef = np.linalg.lstsq(design[ok], target[ok], rcond=None)[0]
        self.floor = target[ok].min()  # a linear fit can otherwise go negative
        return self

    def variance_forecast(self, design: np.ndarray) -> np.ndarray:
        return np.maximum(design @ self.coef, self.floor)


def trailing_mean(x: np.ndarray, window: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    total = np.cumsum(np.r_[0.0, x])
    out[window - 1 :] = (total[window:] - total[:-window]) / window
    return out


def future_mean(x: np.ndarray, horizon: int) -> np.ndarray:
    """Mean of x over days t+1 to t+horizon; NaN where that runs past the end."""
    out = np.full(len(x), np.nan)
    out[:-horizon] = trailing_mean(x, horizon)[horizon:]
    return out


def ewma_variance(r: np.ndarray, decay: float = EWMA_DECAY) -> np.ndarray:
    """RiskMetrics variance for day t+1 given returns through day t."""
    start = np.mean(r[:21] ** 2)
    return lfilter([1 - decay], [1, -decay], r**2, zi=[decay * start])[0]
