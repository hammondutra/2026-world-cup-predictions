"""Figures for the README."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import elo

BLUE, ORANGE, INK, GREY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": GREY,
                     "text.color": INK, "xtick.color": GREY, "ytick.color": GREY,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})


def _save(fig, path, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def calibration(table, path):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = table["Mean gap"]
    ax.errorbar(x, 100 * table["Favourite won"], yerr=196 * table.SE, fmt="o", color=INK,
                ms=7, capsize=3, label="What happened (95% interval)", zorder=3)
    ax.plot(x, 100 * table["Poisson goals model"], color=BLUE, lw=2, marker="s", ms=5,
            label="Poisson goals model")
    ax.plot(x, 100 * table["June 2026 formula"], color=ORANGE, lw=2, marker="^", ms=6,
            label="June 2026 formula")
    ax.set(xlabel="Elo gap between the teams (including home advantage)",
           ylabel="Favourite wins (%)", ylim=(30, 102))
    ax.legend(frameon=False, loc="lower right")
    _save(fig, path, "The June formula gave strong favourites too little credit")


def k_factors(history, table, path):
    """One-dimensional slices of the objective through the converged minimum."""
    mask = history.between("2000-01-01", "2026-06-11")
    names = ["Friendly", "Qualifier", "Continental", "World Cup"]
    best = table[table.converged == True].iloc[0]  # noqa: E712
    june = table[table.Setting.str.startswith("June")].iloc[0]
    centre = best[names].to_numpy(float)
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.6), sharey=True)
    for i, (ax, name) in enumerate(zip(axes, names)):
        grid = np.linspace(5, 70, 27)
        loss = []
        for v in grid:
            k = centre.copy()
            k[i] = v
            loss.append(elo.squared_error(history, mask, (*k, 30.0), 100.0))
        ax.plot(grid, loss, color=GREY, lw=2)
        ax.axvline(june[name], color=ORANGE, lw=2, ls="--", label="June (stopped at 50 steps)")
        ax.axvline(centre[i], color=BLUE, lw=2, label="Converged")
        ax.set(xlabel=f"{name} K")
    axes[0].set_ylabel("Mean squared error")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9.5, ncols=2, loc="upper right")
    _save(fig, path, "The K-factor search had not converged, but the minimum is very flat")


def title_odds(forecast, june_model, n, path, top=12):
    old = pd.read_csv(elo.DATA / "legacy_monte_carlo_champion_probabilities.csv").set_index("Team")["Champion %"]
    new = forecast.head(top).iloc[::-1]
    y = np.arange(top)
    p = old[new.Team].to_numpy()
    fig, ax = plt.subplots(figsize=(8, 5.4))
    ax.errorbar(100 * p, y + 0.14, xerr=196 * np.sqrt(p * (1 - p) / 600), fmt="^", color=ORANGE,
                ms=7, capsize=3, label="June 2026: 600 simulations")
    ax.errorbar(100 * new.Champion, y - 0.14, xerr=196 * new["Champion SE"], fmt="s", color=BLUE,
                ms=6, capsize=3, label=f"Revised: {n:,} simulations")
    ax.set_yticks(y, new.Team)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Chance of winning the title (%), with 95% simulation error", xlim=(0, None))
    ax.legend(frameon=False, loc="lower right")
    _save(fig, path, "Title odds: 600 runs could not separate Argentina from Spain")
