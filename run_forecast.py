"""Fit, test and simulate the revised model. Takes about two minutes.

    python run_forecast.py                       # writes results/
    python run_forecast.py --simulations 20000   # faster, noisier
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from wc2026 import elo, evaluate, figures, match_model, tournament

OUT = Path(__file__).resolve().parent / "results"
JUNE_START = (20, 40, 50, 60)


def june_objective(history, mask):
    """The objective optimized in June: four K-factors, others fixed."""
    def f(p):
        if min(p) < 0 or p[0] >= p[3]:
            return 999.0
        return elo.squared_error(history, mask, (*p, 30.0), 100.0)
    return f


def k_factor_study(history):
    """Did the June search converge, and do the K-factors matter?"""
    from scipy.optimize import minimize
    mask = history.between("2000-01-01", "2026-06-11")
    f = june_objective(history, mask)
    rows = [dict(Setting="Hand-picked start", K=JUNE_START, iterations=0, converged=None),
            dict(Setting="June 2026 (published)", K=elo.JUNE_K[:4], iterations=50, converged=False)]
    for start in (JUNE_START, (30, 30, 30, 40), (10, 20, 30, 50), (40, 60, 60, 90)):
        r = minimize(f, start, method="Nelder-Mead",
                     options=dict(maxiter=1000, xatol=0.05, fatol=1e-8))
        rows.append(dict(Setting=f"Converged from {start}", K=tuple(r.x),
                         iterations=r.nit, converged=bool(r.success)))
    rows.append(dict(Setting="Every K = 30", K=(30.0,) * 4, iterations=0, converged=None))
    out = pd.DataFrame(rows)
    k = pd.DataFrame(out.pop("K").tolist(), columns=["Friendly", "Qualifier", "Continental", "World Cup"])
    out = pd.concat([out[["Setting"]], k, out[["iterations", "converged"]]], axis=1)
    out["Mean squared error"] = [elo.squared_error(history, mask, (*row, 30.0), 100.0)
                                 for row in k.to_numpy()]
    return out


def ablation(ratings, model, n, seed):
    """Change one thing at a time, from the June model to the revised one."""
    june, old = match_model.JuneModel(), tournament.june_slots()
    steps = [
        ("June 2026 model", dict(model=june, hosts=False, head_to_head=False, slots=old)),
        ("+ fitted goals model", dict(model=model, hosts=False, head_to_head=False, slots=old)),
        ("+ head-to-head tiebreaks", dict(model=model, hosts=False, slots=old)),
        ("+ FIFA Annex C bracket", dict(model=model, hosts=False)),
        ("+ host advantage (revised model)", dict(model=model)),
    ]
    teams = ["Spain", "Argentina", "France", "Brazil", "Mexico", "United States", "Canada"]
    runs = {name: tournament.simulate(ratings, n=n, seed=seed, **kw) for name, kw in steps}
    table = pd.DataFrame({name: r.set_index("Team").Champion[teams] for name, r in runs.items()}).T
    return table.rename_axis("Model").reset_index(), runs


def main(n, seed):
    OUT.mkdir(exist_ok=True)
    history, ratings = elo.load_history(), elo.june_ratings()

    _, rebuilt = history.run()
    gap = max(abs(rebuilt[t] - r) for t, r in ratings.items())
    print(f"Published ratings rebuilt from the archived data to within {gap:.4f} Elo points")

    diff, _ = history.run()
    mask = history.between("2000-01-01", "2026-06-11")
    model = match_model.PoissonModel.fit(diff[mask], history.home_goals[mask], history.away_goals[mask])
    print(f"Goals model: a={model.a:.4f}, b={model.b:.4f}, rho={model.rho:.4f}")

    k_table = k_factor_study(history)
    held_out, gain, calibration, k = evaluate.holdout(history)
    cups, cup_gain = evaluate.past_world_cups(history)
    y2026, gain_2026 = evaluate.world_cup_2026(history, model)
    accuracy = pd.concat([held_out, cups, y2026], ignore_index=True)

    ablations, runs = ablation(ratings, model, n, seed)
    forecast = runs["+ host advantage (revised model)"]

    forecast.to_csv(OUT / "forecast.csv", index=False, float_format="%.5f")
    accuracy.to_csv(OUT / "accuracy.csv", index=False, float_format="%.4f")
    calibration.to_csv(OUT / "calibration.csv", index=False, float_format="%.4f")
    k_table.to_csv(OUT / "k_factors.csv", index=False, float_format="%.6f")
    ablations.to_csv(OUT / "ablation.csv", index=False, float_format="%.4f")
    (OUT / "summary.json").write_text(json.dumps({
        "simulations": n, "seed": seed, "max_rating_difference": round(gap, 5),
        "goals_model": {"a": round(model.a, 5), "b": round(model.b, 5), "rho": round(model.rho, 5)},
        "log_loss_gain_june_to_revised_with_95pct_interval": {
            name: [round(float(v), 4) for v in g] for name, g in
            (("internationals_2018_to_march_2026", gain), ("world_cups_2010_2022", cup_gain),
             ("world_cup_2026", gain_2026))},
    }, indent=2) + "\n")

    figures.calibration(calibration, OUT / "calibration.png")
    figures.k_factors(history, k_table, OUT / "k_factors.png")
    figures.title_odds(forecast, runs["June 2026 model"], n, OUT / "title_odds.png")

    for t in (k_table, accuracy, calibration, ablations, forecast.head(12)):
        print("\n" + t.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--simulations", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    if a.simulations < 1:
        p.error("--simulations must be positive")
    main(a.simulations, a.seed)
