# Data

| File | Contents | Source |
|---|---|---|
| `international_results_2026-05-13.csv.gz` | 49,257 men's internationals up to 31 March 2026, plus the 72 World Cup fixtures without scores | [martj42/international_results](https://github.com/martj42/international_results), commit `d903138662b44ba5a31fcfd86ffc111ba8c313fa` (CC0) |
| `optimized_elo_2026.csv` | The 48 Elo ratings published in June 2026 | `legacy/original_team_ratings.ipynb` |
| `annex_c.csv` | Which third-placed team each group winner meets, for all 495 combinations | FIFA World Cup 26 regulations, Annex C, taken from two public transcriptions that agree on every row ([1](https://github.com/ghidtm44/match77-odds), [2](https://github.com/bigdave232003/worldcup-2026-predictions)) |
| `world_cup_2026_results.csv` | The 104 real matches. Used only to score the model | martj42/international_results, July 2026 |
| `legacy_monte_carlo_*.csv` | Output of the 600-run June simulation | `world_cup_simulation.py` |

**How the match history was identified.** The June notebook downloaded the latest
version of the dataset without recording which one. Rebuilding the ratings from
every revision between 1 April and 31 July 2026 gives the published numbers to
within 0.002 Elo points for two of them, 28 April and 13 May, which differ by a single 2013
friendly. Every other revision misses by at least 4 points. The remaining 0.002 is
consistent with the notebook's sort, which did not fix the order of matches played on the same day.
So the June ratings used no match after 31 March 2026.

The World Cup score of a match that went to extra time includes extra time.
