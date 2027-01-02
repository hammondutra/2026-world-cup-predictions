# Predicting the 2026 World Cup with Elo ratings and Monte Carlo

**Hammon Dutra**

How likely was each team to win the 2026 World Cup, judging only by results from before it started? This project rates every national team from 49,257 matches, turns rating gaps into goals, and plays the 48-team tournament 100,000 times.

| | Reach round of 32 | Reach semi-final | Reach final | **Win the title** |
|---|---:|---:|---:|---:|
| Spain | 99.6% | 43.7% | 30.5% | **20.0%** |
| Argentina | 98.3% | 42.3% | 29.7% | **19.0%** |
| France | 97.0% | 36.7% | 21.7% | **13.0%** |
| Brazil | 96.8% | 25.5% | 13.4% | **7.0%** |
| Colombia | 92.9% | 18.8% | 10.2% | **4.9%** |

Spain beat Argentina 1–0 in the real final. That is a pleasant result for the model but weak evidence for it, since one tournament is one draw from the distribution. The real tests are [below](#does-it-work).

There are two versions here. The **June 2026 model** was made before the tournament and is kept as it was. The **revised model** was built after the tournament, to fix problems found in the first one. It uses the same ratings and is fitted only on matches played before the tournament.

## How it works

**1. Ratings.** After each match, a team's Elo rating moves by $K \cdot G \cdot (S - E)$. Here $S$ is the result (1, ½ or 0), $G$ grows with the margin, $K$ depends on the competition, and

$$E = \frac{1}{1 + 10^{-(R_A - R_B)/400}}$$

is the expected score. The home team gets 100 extra points in this formula.

**2. Goals.** With $d = R_A - R_B$, the two teams score Poisson numbers of goals with means $e^{a + bd/400}$ and $e^{a - bd/400}$. A Dixon–Coles term $\rho$ corrects the frequency of low scores. Maximum likelihood gives $a = 0.188$, $b = 0.791$, $\rho = -0.051$.

**3. Tournament.** Each simulation plays 72 group matches, ranks the groups by FIFA's 2026 rules, places the eight best third-placed teams using FIFA's 495-row table (Annex C), and plays the knockout rounds with extra time and penalties.

With 100,000 runs, the simulation error on a 20% chance is about ±0.25 points (95%).

## What was wrong with the June model

**Favourites were underrated.** The June formula was $P(\text{win}) = (1 - P(\text{draw})) \cdot E$. But $E$ is an expected score, so $E = P(\text{win}) + \tfrac12 P(\text{draw})$. Mixing up the two pulls every favourite towards 50%. In matches since 2018 with a gap of 400–600 points, the formula gave the favourite a 75% chance; favourites won 88%.

![Favourite win rate against rating gap](results/calibration.png)

**The optimizer had not converged.** The K-factors were fitted with Nelder–Mead, capped at 50 iterations, and the search hit the cap. Run to convergence, four different starting points all reach the same minimum:

| K-factors | Friendly | Qualifier | Continental | World Cup | Mean squared error |
|---|---:|---:|---:|---:|---:|
| June (stopped at 50 iterations) | 27.1 | 30.8 | 27.4 | 37.6 | 0.13239 |
| Converged | 28.0 | 28.5 | 21.3 | 32.6 | 0.13235 |
| No tuning, every K = 30 | 30.0 | 30.0 | 30.0 | 30.0 | 0.13240 |

The more useful lesson is in the last column. The minimum is so flat that tuning K barely matters, so the published ratings were kept.

![Slices of the objective through the minimum](results/k_factors.png)

**600 simulations were too few.** The June run had Argentina ahead of Spain, 21.5% to 19.3%. The 95% simulation error on each number was over 3 points. Run 100,000 times, the *same June model* puts Spain ahead, 20.3% to 19.3%.

![Title odds with simulation error](results/title_odds.png)

**Some tournament rules were missing.** Groups were ranked by goal difference before head-to-head results, which is not the 2026 rule. Third-placed teams were given any eligible slot, which matched FIFA's table in only 17 of 495 cases. The three hosts had no home advantage.

Fixing all of this moves the favourites' title odds by about a point or less. The largest relative change is for the hosts: the United States goes from 0.1% to 0.7%. See [`results/ablation.csv`](results/ablation.csv) for the effect of each step.

## Does it work?

Log loss on matches the model was not fitted to (lower is better). For the first two rows, K-factors and goal parameters are refitted using only earlier matches.

| Test | Matches | Venue only | June formula | Revised |
|---|---:|---:|---:|---:|
| All internationals, 2018 to March 2026 | 7,961 | 1.047 | 0.883 | **0.870** |
| World Cup group matches, 2010–2022 | 192 | 1.078 | 0.979 | 0.980 |
| World Cup 2026 group matches | 72 | 1.073 | 0.897 | 0.905 |

- Both versions clearly beat a baseline that knows only who is at home.
- On all internationals, the revised model beats the June formula by 0.013 (95% bootstrap interval 0.010 to 0.017).
- At World Cups the two cannot be told apart. The intervals for 2010–2022 (−0.018 to 0.012) and 2026 (−0.055 to 0.035) both contain zero. Few World Cup matches have the large rating gaps where the June formula fails, and the samples are small.

## Limitations

- **Ratings are treated as exact.** The error bars cover simulation noise only. Uncertainty about each team's strength would widen them.
- **The ratings stop on 31 March 2026.** They miss the warm-up matches in May and June, and know nothing about squads or injuries.
- **The revision came after the tournament.** No 2026 World Cup result was used to fit it, but the results were known when deciding what to fix.
- **Simplifications.** Home advantage is fixed at 100 points, shootouts are 50/50, Elo replaces the FIFA ranking as the last tiebreaker, and disciplinary points are ignored. Scores in the data include extra time, which slightly inflates the goal rates.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run_forecast.py                      # revised model: fit, tests, 100,000 simulations (~2 min)
python world_cup_simulation.py --no-plots   # replay the June 2026 model
python -m unittest discover -s tests
```

## Repository

| Path | Contents |
|---|---|
| [`wc2026/`](wc2026/) | Revised model: ratings, goals model, tournament, evaluation, figures |
| [`results/`](results/) | Its forecast, tests and figures |
| [`data/`](data/) | Match history, ratings, FIFA table and real results, [with sources](data/README.md) |
| [`world_cup_simulation.py`](world_cup_simulation.py), [`outputs/`](outputs/) | The June 2026 model and its output |
| [`world_cup_explained.ipynb`](world_cup_explained.ipynb) | Walkthrough of the June 2026 model |
| [`AUDIT.md`](AUDIT.md) | Every known issue and its status |
| [`legacy/`](legacy/) | The original notebooks, unedited |
