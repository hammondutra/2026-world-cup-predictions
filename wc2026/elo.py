"""Elo ratings from the archived match history, and the K-factor fit.

The match history is one fixed revision of github.com/martj42/international_results
(see data/README.md), so everything here uses only matches played by 2026-03-31.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

DATA = Path(__file__).resolve().parents[1] / "data"
CATEGORIES = ("friendly", "qualifier", "continental", "world_cup", "other")
CONTINENTAL = ("euro", "copa américa", "african cup", "asian cup", "gold cup")

# K-factors and home advantage used for the ratings published in June 2026.
JUNE_K = (27.09, 30.77, 27.41, 37.61, 30.0)
JUNE_HOME = 100.0


def category(tournament):
    t = tournament.lower()
    if "friendly" in t:
        return 0
    if "qualification" in t:
        return 1
    if "world cup" in t:
        return 3
    if any(name in t for name in CONTINENTAL):
        return 2
    return 4


def expected_score(diff):
    """Elo expected score, i.e. P(win) + P(draw) / 2, for a rating difference."""
    return 1 / (1 + 10 ** (-np.asarray(diff, dtype=float) / 400))


class History:
    """Match history in arrays, so one pass over ~49,000 matches takes ~25 ms."""

    def __init__(self, df):
        # A stable sort keeps same-day matches in file order on every machine.
        df = df.dropna(subset=["home_score", "away_score"])
        df = df.sort_values("date", kind="stable").reset_index(drop=True)
        self.df = df
        self.teams = sorted(set(df.home_team) | set(df.away_team))
        index = {t: i for i, t in enumerate(self.teams)}
        self.date = pd.to_datetime(df.date).to_numpy()
        self.home_goals = df.home_score.to_numpy(int)
        self.away_goals = df.away_score.to_numpy(int)
        self.neutral = df.neutral.to_numpy(bool)
        margin = self.home_goals - self.away_goals
        self.score = 0.5 + 0.5 * np.sign(margin)
        size = np.abs(margin)
        g = np.where(size <= 1, 1.0, np.where(size == 2, 1.5, (11 + size) / 8))
        self._rows = list(zip(
            df.home_team.map(index), df.away_team.map(index), self.neutral.tolist(),
            self.score.tolist(), g.tolist(), df.tournament.map(category)))

    def run(self, k=JUNE_K, home=JUNE_HOME, before=None):
        """Return (pre-match rating differences, final ratings).

        The difference is home minus away and includes home advantage. With
        `before`, matches on or after that date are ignored.
        """
        n = len(self._rows)
        if before is not None:
            n = int(np.searchsorted(self.date, np.datetime64(before)))
        r = [1500.0] * len(self.teams)
        diff = np.empty(n)
        for i, (h, a, neutral, s, g, c) in enumerate(self._rows[:n]):
            d = r[h] - r[a] + (0.0 if neutral else home)
            diff[i] = d
            change = k[c] * g * (s - 1 / (1 + 10 ** (-d / 400)))
            r[h] += change
            r[a] -= change
        return diff, dict(zip(self.teams, r))

    def between(self, start, end):
        """Mask of matches with start <= date < end."""
        return (self.date >= np.datetime64(start)) & (self.date < np.datetime64(end))


@lru_cache(maxsize=1)
def load_history():
    return History(pd.read_csv(DATA / "international_results_2026-05-13.csv.gz"))


def june_ratings():
    """The 48 ratings published before the tournament."""
    df = pd.read_csv(DATA / "optimized_elo_2026.csv")
    return dict(zip(df.Team, df.Pre_Tournament_Elo))


def squared_error(history, mask, k, home):
    """Mean squared error of the expected score on the masked matches."""
    end = int(np.flatnonzero(mask)[-1]) + 1
    before = history.date[end] if end < len(history.date) else None
    diff, _ = history.run(k, home, before=before)
    m = mask[:len(diff)]
    return float(np.mean((expected_score(diff[m]) - history.score[:len(diff)][m]) ** 2))


def fit_k(history, mask, start=(20, 40, 50, 60, 30, 100), max_iter=5000):
    """Fit five K-factors and home advantage by Nelder-Mead, run to convergence."""
    def objective(p):
        return 1e3 if min(p) < 0 else squared_error(history, mask, tuple(p[:5]), p[5])
    return minimize(objective, start, method="Nelder-Mead",
                    options=dict(maxiter=max_iter, xatol=0.05, fatol=1e-9))
