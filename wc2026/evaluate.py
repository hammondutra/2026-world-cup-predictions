"""Out-of-sample tests of the match models."""
import numpy as np
import pandas as pd

from .elo import DATA, JUNE_HOME, june_ratings, fit_k
from .match_model import JuneModel, PoissonModel

TRAIN, TEST = ("2000-01-01", "2018-01-01"), ("2018-01-01", "2026-06-11")
CUPS = {2010: "2010-06-11", 2014: "2014-06-12", 2018: "2018-06-14", 2022: "2022-11-20"}


def outcome(goals, conceded):
    """0 = win, 1 = draw, 2 = loss for the first team."""
    return 1 - np.sign(np.asarray(goals) - np.asarray(conceded)).astype(int)


def log_loss(p, y):
    return -np.log(p[np.arange(len(y)), y])


def rps(p, y):
    """Ranked probability score, which respects the order win > draw > loss."""
    truth = np.eye(3)[y]
    return ((p.cumsum(1) - truth.cumsum(1))[:, :2] ** 2).sum(1) / 2


def base_rates(y, neutral, y_new, neutral_new):
    """Baseline that knows only the venue: past outcome frequencies."""
    out = np.zeros((len(y_new), 3))
    for v in (False, True):
        out[neutral_new == v] = np.bincount(y[neutral == v], minlength=3) / (neutral == v).sum()
    return out


def gain_interval(a, b, n=5000, seed=0):
    """Mean reduction in loss from a to b, with a 95% paired bootstrap interval."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(len(d), size=len(d))].mean() for _ in range(n)])
    return d.mean(), *np.quantile(means, [0.025, 0.975])


def _row(sample, model, p, y):
    return dict(Sample=sample, Model=model, Matches=len(y),
                LogLoss=log_loss(p, y).mean(), RPS=rps(p, y).mean())


def holdout(history):
    """Fit on 2000-2017, test on every later pre-tournament match."""
    train, test = history.between(*TRAIN), history.between(*TEST)
    k = fit_k(history, train)
    diff, _ = history.run(tuple(k.x[:5]), k.x[5])
    model = PoissonModel.fit(diff[train], history.home_goals[train], history.away_goals[train])
    y = outcome(history.home_goals, history.away_goals)
    probs = {
        "Venue base rates": base_rates(y[train], history.neutral[train], y[test], history.neutral[test]),
        "June 2026 formula": JuneModel().outcomes(diff[test]),
        "Poisson goals model": model.outcomes(diff[test]),
    }
    table = pd.DataFrame([_row("All internationals, 2018 to March 2026", m, p, y[test])
                          for m, p in probs.items()])
    gain = gain_interval(log_loss(probs["June 2026 formula"], y[test]),
                         log_loss(probs["Poisson goals model"], y[test]))
    return table, gain, calibration(diff[test], y[test], probs), k


def calibration(diff, y, probs):
    """How often the favourite won, against what each model said, by rating gap."""
    fav = np.where(diff >= 0, 0, 2)
    won = y == fav
    edges = [0, 50, 100, 200, 300, 400, 600, 2000]
    rows = []
    for lo, hi in zip(edges, edges[1:]):
        m = (np.abs(diff) >= lo) & (np.abs(diff) < hi)
        idx = np.flatnonzero(m)
        p = won[m].mean()
        rows.append({"Elo gap": f"{lo}-{hi}" if hi < 2000 else f"{lo}+", "Matches": m.sum(),
                     "Mean gap": np.abs(diff[m]).mean(), "Favourite won": p,
                     "SE": np.sqrt(p * (1 - p) / m.sum()),
                     **{name: q[idx, fav[idx]].mean() for name, q in probs.items()
                        if name != "Venue base rates"}})
    return pd.DataFrame(rows)


def past_world_cups(history):
    """Group matches of 2010-2022, with ratings and fits frozen before each tournament."""
    y_all = outcome(history.home_goals, history.away_goals)
    parts = {"June 2026 formula": [], "Poisson goals model": [], "Venue base rates": []}
    ys = []
    for year, start in CUPS.items():
        train = history.between("2000-01-01", start)
        k = fit_k(history, train)
        diff, ratings = history.run(tuple(k.x[:5]), k.x[5], before=start)
        t = train[:len(diff)]
        model = PoissonModel.fit(diff[t], history.home_goals[:len(diff)][t],
                                 history.away_goals[:len(diff)][t])
        d = history.df
        cup = d[(d.tournament == "FIFA World Cup") & (d.date >= start)].head(48)
        gap = (cup.home_team.map(ratings) - cup.away_team.map(ratings)
               + np.where(cup.neutral, 0, k.x[5])).to_numpy(float)
        y = outcome(cup.home_score, cup.away_score)
        ys.append(y)
        parts["June 2026 formula"].append(JuneModel().outcomes(gap))
        parts["Poisson goals model"].append(model.outcomes(gap))
        parts["Venue base rates"].append(base_rates(
            y_all[train], history.neutral[train], y, cup.neutral.to_numpy(bool)))
    y = np.concatenate(ys)
    probs = {m: np.concatenate(p) for m, p in parts.items()}
    table = pd.DataFrame([_row("World Cup group matches, 2010-2022", m, p, y)
                          for m, p in probs.items()])
    return table, gain_interval(log_loss(probs["June 2026 formula"], y),
                                log_loss(probs["Poisson goals model"], y))


def world_cup_2026(history, model):
    """The 72 group matches of 2026, with the published June ratings held fixed."""
    r = june_ratings()
    d = pd.read_csv(DATA / "world_cup_2026_results.csv")
    d = d[d.stage == "group"]
    neutral = d.neutral.to_numpy(bool)
    gap = (d.home_team.map(r) - d.away_team.map(r)).to_numpy()
    y = outcome(d.home_score, d.away_score)
    past = history.between("2000-01-01", "2026-06-11")
    y_past = outcome(history.home_goals, history.away_goals)[past]
    probs = {
        "Venue base rates": base_rates(y_past, history.neutral[past], y, neutral),
        # In June, host advantage was left out of the tournament simulation.
        "June 2026 formula": JuneModel().outcomes(gap),
        "Poisson goals model": model.outcomes(gap + np.where(neutral, 0, JUNE_HOME)),
    }
    table = pd.DataFrame([_row("World Cup 2026 group matches", m, p, y)
                          for m, p in probs.items()])
    return table, gain_interval(log_loss(probs["June 2026 formula"], y),
                                log_loss(probs["Poisson goals model"], y))
