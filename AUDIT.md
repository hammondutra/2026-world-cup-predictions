# Issue log

What was found in the June 2026 model and what was done about it. The first audit was on 28 September 2026 and the revision on 31 December 2026.

## Fixed

| Issue in the June model | Effect | Fix |
|---|---|---|
| Expected score used as a win probability in `match_probs()` | Favourites with a 400–600 point gap given 75% instead of the observed 88% | Goals model fitted by maximum likelihood (`wc2026/match_model.py`) |
| Winning margin drawn from one fixed distribution, whatever the rating gap | Goal difference, a tiebreaker, was unrelated to strength | Same goals model |
| Nelder–Mead stopped at its limit of 50 iterations | K-factors reported as optimal were not | Run to convergence from four starts (`results/k_factors.csv`). The effect on accuracy is negligible, so the published ratings were kept |
| No holdout for the K-factors | Accuracy was measured on the data used for fitting | Fit on 2000–2017, test on 2018–2026, plus the last five World Cups (`results/accuracy.csv`) |
| 600 simulations | Argentina and Spain in the wrong order for the model's own assumptions | 100,000 simulations, with standard errors |
| Goal difference ranked before head-to-head | Not the 2026 rule | `rank_group()` in `wc2026/tournament.py` |
| Third-placed teams assigned by backtracking | Matched FIFA's table in 17 of 495 cases | Annex C table, checked against the real round of 32 |
| No home advantage for the hosts | Title odds of Mexico, Canada and the United States too low | 100 points in matches played in their own country, as in the ratings |
| Training data revision not recorded | It was unclear whether later results had leaked in | Revision identified and archived. The last match used was on 31 March 2026 ([how](data/README.md)) |

## Still open

See the limitations in the [README](README.md#limitations).

## Two sets of June numbers

Two different simulations from June 2026 exist and should not be mixed.

| | Runs | Bracket | Spain | Argentina |
|---|---:|---|---:|---:|
| `legacy/original_seeded_bracket.ipynb` | 1,000 | Generic seeding, not the World Cup's | 21.7% | 21.2% |
| `world_cup_simulation.py` | 600 | Real slots, approximate third places | 19.3% | 21.5% |

Some early presentation slides quoted one while showing charts from the other.

## Checks

`python -m unittest discover -s tests` verifies, among other things, that

- the archived data rebuilds the 48 published ratings to within 0.002 points;
- the June script reproduces its archived 600-run table (to floating-point precision);
- the new engine, given June's assumptions, agrees with that table within simulation error;
- the group ranking and Annex C table, applied to the real 2026 group results, give the real round of 32.

File hashes of the June originals are in [`SOURCE_MANIFEST.json`](SOURCE_MANIFEST.json).

## References

- [FIFA: 2026 format](https://gpcustomersupportfwc2026.tickets.fifa.com/hc/en-gb/articles/28784798873117-9-What-is-the-format-for-the-FIFA-World-Cup-2026-tournament) and [knockout results](https://www.fifa.com/en/tournaments/mens/worldcup/2026/articles/knockout-stage-match-schedule-bracket)
- M. Dixon and S. Coles (1997), "Modelling association football scores and inefficiencies in the football betting market", *Applied Statistics* 46(2)
