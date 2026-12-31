import unittest

import numpy as np
import pandas as pd

import world_cup_simulation as june
from wc2026 import elo, match_model, tournament

MODEL = match_model.PoissonModel(0.18766, 0.79110, -0.05092)


class Ratings(unittest.TestCase):
    def test_archived_data_rebuilds_the_published_ratings(self):
        _, rebuilt = elo.load_history().run()
        for team, rating in elo.june_ratings().items():
            self.assertAlmostEqual(rebuilt[team], rating, delta=0.002)

    def test_no_match_after_the_forecast(self):
        self.assertLess(elo.load_history().date.max(), np.datetime64("2026-06-11"))


class MatchModels(unittest.TestCase):
    DIFF = np.array([-600.0, -150, 0, 75, 400])

    def test_tables_are_distributions(self):
        for m in (MODEL, match_model.JuneModel()):
            t = m.table(self.DIFF)
            self.assertTrue((t >= 0).all())
            np.testing.assert_allclose(t.sum((1, 2)), 1)
            np.testing.assert_allclose(match_model.outcome_probs(t), m.outcomes(self.DIFF), atol=1e-12)

    def test_swapping_the_teams_mirrors_the_probabilities(self):
        for m in (MODEL, match_model.JuneModel()):
            np.testing.assert_allclose(m.outcomes(self.DIFF), m.outcomes(-self.DIFF)[:, ::-1], atol=1e-12)
            np.testing.assert_allclose(m.advance(self.DIFF) + m.advance(-self.DIFF), 1)

    def test_june_formula_is_the_archived_one(self):
        ratings = {"A": 1900.0, "B": 1650.0}
        np.testing.assert_allclose(match_model.JuneModel().outcomes(250.0),
                                   june.match_probs("A", "B", ratings))

    def test_fit_recovers_known_parameters(self):
        rng = np.random.default_rng(1)
        diff = rng.normal(0, 250, 60_000)
        lam, mu = match_model.PoissonModel(0.2, 0.8, 0).rates(diff)
        fit = match_model.PoissonModel.fit(diff, rng.poisson(lam), rng.poisson(mu))
        np.testing.assert_allclose([fit.a, fit.b, fit.rho], [0.2, 0.8, 0], atol=0.02)


class Rules(unittest.TestCase):
    def test_annex_c_covers_every_case_legally(self):
        table = tournament.annex_c()
        self.assertEqual(len(table), 495)
        allowed = {s["left"][1]: s["right"][1] for s in june.R32_SLOTS if s["right"][0] == "T"}
        for key, row in table.items():
            self.assertEqual(set(row.values()), set(key))
            self.assertTrue(all(g in allowed[w] for w, g in row.items()))

    def test_annex_c_gives_the_real_2026_round_of_32(self):
        d = pd.read_csv(elo.DATA / "world_cup_2026_results.csv")
        played = {frozenset(p) for p in d[d.stage == "R32"][["home_team", "away_team"]].to_numpy()}
        place = self.real_standings(d)
        thirds = {"Paraguay": "D", "Sweden": "F", "Ecuador": "E", "DR Congo": "K",
                  "Bosnia and Herzegovina": "B", "Senegal": "I", "Algeria": "J", "Ghana": "L"}
        row = tournament.annex_c()["".join(sorted(thirds.values()))]
        for winner, third in row.items():
            self.assertIn(frozenset((place[winner][0], place[third][2])), played)

    @staticmethod
    def real_standings(d):
        """Rank the real 2026 groups with the simulator's own tiebreakers."""
        ratings = elo.june_ratings()
        score = {}
        for r in d[d.stage == "group"].itertuples():
            score[r.home_team, r.away_team] = (r.home_score, r.away_score)
            score[r.away_team, r.home_team] = (r.away_score, r.home_score)
        out = {}
        for g, teams in june.GROUPS.items():
            goals = np.array([[score[teams[i], teams[j]] for i, j in tournament.PAIRS]])
            order = tournament.rank_group(goals, np.array([ratings[t] for t in teams]))[0][0]
            out[g] = [teams[i] for i in order]
        return out

    def test_head_to_head_comes_before_goal_difference(self):
        # Teams 0 and 1 both finish on 6 points. Team 1 won their match, while
        # team 0 has the better overall goal difference.
        goals = np.array([[(0, 1), (5, 0), (5, 0), (0, 1), (1, 0), (0, 0)]])
        flat = np.zeros(4)
        self.assertEqual(tournament.rank_group(goals, flat)[0][0][0], 1)
        self.assertEqual(tournament.rank_group(goals, flat, head_to_head=False)[0][0][0], 0)


class Simulation(unittest.TestCase):
    def test_counts_add_up(self):
        r = tournament.simulate(elo.june_ratings(), MODEL, n=2000, seed=1)
        for stage, places in zip(tournament.STAGES, (32, 16, 8, 4, 2, 1)):
            self.assertAlmostEqual(r[stage].sum(), places)

    def test_same_seed_same_result(self):
        a, b = (tournament.simulate(elo.june_ratings(), MODEL, n=500, seed=3) for _ in range(2))
        pd.testing.assert_frame_equal(a, b)

    def test_fast_engine_agrees_with_the_june_code(self):
        """With June's assumptions, the new engine matches the archived 600 runs."""
        new = tournament.simulate(elo.june_ratings(), match_model.JuneModel(), n=40_000, hosts=False,
                                  head_to_head=False, slots=tournament.june_slots()).set_index("Team")
        old = pd.read_csv(elo.DATA / "legacy_monte_carlo_stage_probabilities.csv").set_index("Team")
        for stage in tournament.STAGES:
            p = new[stage]
            z = (old[f"{stage} %"][p.index] - p) / np.sqrt(p * (1 - p) / 600 + 1e-6)
            self.assertLess(np.abs(z).max(), 4.5, stage)
            self.assertLess(np.sqrt((z ** 2).mean()), 1.35, stage)


if __name__ == "__main__":
    unittest.main()
