"""Match models: the June 2026 formula and the fitted Poisson goals model.

Both return a scoreline table P[i, j] = P(first team scores i, second scores j)
for a rating difference, so the same tournament code runs either one.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from .elo import expected_score

MAX_GOALS = 15
_GOALS = np.arange(MAX_GOALS + 1)


def outcome_probs(table):
    """Win, draw and loss probabilities from scoreline tables (..., i, j)."""
    win = np.tril(table, -1).sum((-2, -1))
    draw = np.trace(table, axis1=-2, axis2=-1)
    return np.stack([win, draw, 1 - win - draw], axis=-1)


class JuneModel:
    """Original match model, kept as the baseline.

    It sets P(win) = (1 - P(draw)) * E. Elo's E is an expected score, so the
    consistent choice would be P(win) = E - P(draw)/2. The June version pulls
    every favourite towards 50%.
    """
    LOSER = np.array([0.50, 0.33, 0.13, 0.04])
    MARGIN = np.array([0.57, 0.27, 0.12, 0.04])
    DRAW = np.array([0.25, 0.46, 0.23, 0.06])

    def outcomes(self, diff):
        diff = np.asarray(diff, dtype=float)
        draw = np.clip(0.18 + 0.12 * np.exp(-np.abs(diff) / 300), 0.16, 0.32)
        e = expected_score(diff)
        return np.stack([(1 - draw) * e, draw, (1 - draw) * (1 - e)], axis=-1)

    def table(self, diff):
        win, draw, loss = np.moveaxis(self.outcomes(diff), -1, 0)
        out = np.zeros(np.shape(diff) + (MAX_GOALS + 1,) * 2)
        for g, p in enumerate(self.DRAW):
            out[..., g, g] = draw * p
        for low, p in enumerate(self.LOSER):
            for m, q in enumerate(self.MARGIN, start=1):
                out[..., low + m, low] = win * p * q
                out[..., low, low + m] = loss * p * q
        return out

    def advance(self, diff):
        """Knockout matches were decided directly by the Elo expected score."""
        return expected_score(diff)


class PoissonModel:
    """Goals ~ Poisson(exp(a +/- b * diff / 400)), with a Dixon-Coles correction.

    rho adjusts the 0-0, 1-0, 0-1 and 1-1 cells, because independent Poisson
    scores produce too few low-scoring draws.
    """

    def __init__(self, a, b, rho):
        self.a, self.b, self.rho = float(a), float(b), float(rho)

    def rates(self, diff):
        x = self.b * np.asarray(diff, dtype=float) / 400
        return np.exp(self.a + x), np.exp(self.a - x)

    def table(self, diff, time=1.0):
        lam, mu = (r[..., None] * time for r in self.rates(diff))
        p = np.exp(_GOALS * np.log(lam) - lam - gammaln(_GOALS + 1))
        q = np.exp(_GOALS * np.log(mu) - mu - gammaln(_GOALS + 1))
        out = p[..., :, None] * q[..., None, :]
        if time == 1.0:
            lam, mu = lam[..., 0], mu[..., 0]
            out[..., 0, 0] *= 1 - lam * mu * self.rho
            out[..., 0, 1] *= 1 + lam * self.rho
            out[..., 1, 0] *= 1 + mu * self.rho
            out[..., 1, 1] *= 1 - self.rho
        return out / out.sum((-2, -1), keepdims=True)

    def outcomes(self, diff):
        return outcome_probs(self.table(diff))

    def advance(self, diff):
        """Win in 90 minutes, or draw and then win in extra time or on penalties.

        Extra time is 30 minutes at the same scoring rates; shootouts are 50/50.
        """
        regular = self.outcomes(diff)
        extra = outcome_probs(self.table(diff, time=1 / 3))
        return regular[..., 0] + regular[..., 1] * (extra[..., 0] + extra[..., 1] / 2)

    @classmethod
    def fit(cls, diff, goals, conceded):
        """Maximum likelihood for (a, b, rho)."""
        x = np.asarray(diff) / 400
        g, c = np.asarray(goals), np.asarray(conceded)
        c00, c01 = (g == 0) & (c == 0), (g == 0) & (c == 1)
        c10, c11 = (g == 1) & (c == 0), (g == 1) & (c == 1)

        def nll(p):
            a, b, rho = p
            lam, mu = np.exp(a + b * x), np.exp(a - b * x)
            tau = np.ones_like(x)
            tau[c00] = 1 - lam[c00] * mu[c00] * rho
            tau[c01] = 1 + lam[c01] * rho
            tau[c10] = 1 + mu[c10] * rho
            tau[c11] = 1 - rho
            ll = g * np.log(lam) - lam + c * np.log(mu) - mu
            return -np.mean(ll + np.log(np.clip(tau, 1e-9, None)))

        fit = minimize(nll, (0.2, 0.8, -0.05), method="Nelder-Mead",
                       options=dict(xatol=1e-7, fatol=1e-12, maxiter=5000))
        if not fit.success:
            raise RuntimeError(fit.message)
        return cls(*fit.x)
