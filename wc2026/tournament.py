"""Vectorised Monte Carlo of the 2026 World Cup (all simulations at once)."""
import numpy as np
import pandas as pd

import world_cup_simulation as june
from .elo import DATA, JUNE_HOME
from .match_model import MAX_GOALS

GROUPS = june.GROUPS
LETTERS = "".join(GROUPS)
TEAMS = [t for teams in GROUPS.values() for t in teams]
INDEX = {t: i for i, t in enumerate(TEAMS)}
PAIRS = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
STAGES = ("Qualified", "R16", "QF", "SF", "Final", "Champion")
WINNERS_VS_THIRD = "ABDEGIKL"

HOSTS = {"Mexico": "Mexico", "Canada": "Canada", "United States": "United States"}
# Knockout matches outside the United States (match number -> country).
VENUE = {75: "Mexico", 79: "Mexico", 92: "Mexico",
         83: "Canada", 85: "Canada", 96: "Canada"}


def annex_c():
    """FIFA's table: set of qualified third-placed groups -> opponents of 1A...1L."""
    df = pd.read_csv(DATA / "annex_c.csv").set_index("qualified_groups")
    return {k: dict(zip(WINNERS_VS_THIRD, row)) for k, row in zip(df.index, df.to_numpy())}


def june_slots():
    """The June backtracking assignment, tabulated for the same 495 sets."""
    winner = {s["match"]: s["left"][1] for s in june.R32_SLOTS if s["right"][0] == "T"}
    out = {}
    for key in annex_c():
        chosen = june.resolve_third_place_slots(set(key))
        out[key] = {winner[m]: g for (m, _), g in chosen.items()}
    return out


def _slot_array(table):
    """Lookup array indexed by a 12-bit mask of the qualified groups."""
    arr = np.full((4096, 12), -1)
    for key, row in table.items():
        mask = sum(1 << LETTERS.index(g) for g in key)
        for w, g in row.items():
            arr[mask, LETTERS.index(w)] = LETTERS.index(g)
    return arr


def rank_group(goals, elo, head_to_head=True):
    """Order four teams; goals has shape (n, 6, 2) in PAIRS order.

    FIFA 2026 order: points; then points, goal difference and goals in matches
    between the tied teams; then overall goal difference and goals. Conduct score
    is not modelled, and Elo stands in for the FIFA ranking as the last criterion.
    With head_to_head=False this is the June order.
    """
    n = len(goals)
    gf = np.zeros((n, 4, 4), int)          # gf[s, i, j]: goals by i against j
    gf[:, PAIRS[:, 0], PAIRS[:, 1]] = goals[..., 0]
    gf[:, PAIRS[:, 1], PAIRS[:, 0]] = goals[..., 1]
    ga = gf.transpose(0, 2, 1)
    points = 3 * (gf > ga) + (gf == ga)
    points[:, range(4), range(4)] = 0
    total = points.sum(2)
    gd, scored = (gf - ga).sum(2), gf.sum(2)
    keys = [np.broadcast_to(elo, (n, 4)), scored, gd]
    if head_to_head:
        tied = total[:, :, None] == total[:, None, :]
        keys += [(gf * tied).sum(2), ((gf - ga) * tied).sum(2), (points * tied).sum(2)]
    keys.append(total)
    order = np.lexsort([-k for k in keys], axis=1)
    return order, total, gd, scored


def simulate(ratings, model, n=100_000, seed=2026, hosts=True, head_to_head=True,
             slots=None, home=JUNE_HOME):
    """Simulate n tournaments. Returns a table of stage frequencies per team."""
    rng = np.random.default_rng(seed)
    elo = np.array([ratings[t] for t in TEAMS])
    country = [HOSTS.get(t) for t in TEAMS]
    lookup = _slot_array(annex_c() if slots is None else slots)
    sims = np.arange(n)

    def bonus(venue):
        return np.array([home * (hosts and c == venue) for c in country], dtype=float)

    # Group stage. Hosts play all three group matches at home.
    own = np.array([home * (hosts and c is not None) for c in country])
    first, second, third = (np.empty((n, 12), int) for _ in range(3))
    third_key = np.empty((n, 12, 4))
    points_sum, rank_sum = np.zeros(48), np.zeros((48, 4))
    for g in range(12):
        ids = np.arange(4 * g, 4 * g + 4)
        a, b = ids[PAIRS[:, 0]], ids[PAIRS[:, 1]]
        tables = model.table(elo[a] + own[a] - elo[b] - own[b])
        goals = np.empty((n, 6, 2), int)
        for m in range(6):
            cell = rng.choice((MAX_GOALS + 1) ** 2, size=n, p=tables[m].ravel())
            goals[:, m] = np.stack(np.divmod(cell, MAX_GOALS + 1), axis=1)
        order, pts, gd, gf = rank_group(goals, elo[ids], head_to_head)
        points_sum[ids] += pts.sum(0)
        for pos in range(4):
            rank_sum[:, pos] += np.bincount(ids[order[:, pos]], minlength=48)
        first[:, g], second[:, g], third[:, g] = (ids[order[:, k]] for k in range(3))
        t = order[:, 2]
        third_key[:, g] = np.stack([pts[sims, t], gd[sims, t], gf[sims, t],
                                    elo[ids][t]], axis=1)

    # Eight best third-placed teams, then their Round of 32 opponents.
    rank = np.lexsort([-third_key[..., k] for k in (3, 2, 1, 0)], axis=1)[:, :8]
    mask = (1 << rank).sum(1)
    opponent = lookup[mask]

    counts = {s: np.zeros(48) for s in STAGES}
    for ids in (first, second):
        counts["Qualified"] += np.bincount(ids.ravel(), minlength=48)
    counts["Qualified"] += np.bincount(third[sims[:, None], rank].ravel(), minlength=48)

    advance = {}
    for venue in ("United States", "Mexico", "Canada"):
        r = elo + bonus(venue)
        advance[venue] = model.advance(r[:, None] - r[None, :])

    won = {}

    def play(match, a, b, stage):
        p = advance[VENUE.get(match, "United States")][a, b]
        won[match] = np.where(rng.random(n) < p, a, b)
        counts[stage] += np.bincount(won[match], minlength=48)

    def team(side):
        code, value = side
        return (first if code == "W" else second)[:, LETTERS.index(value)]

    for s in june.R32_SLOTS:
        if s["right"][0] == "T":
            g = opponent[:, LETTERS.index(s["left"][1])]
            b = third[sims, g]
        else:
            b = team(s["right"])
        play(s["match"], team(s["left"]), b, "R16")
    for stage, pairs in (("QF", june.R16_PAIRS), ("SF", june.QF_PAIRS),
                         ("Final", june.SF_PAIRS), ("Champion", [june.FINAL_PAIR])):
        for match, x, y in pairs:
            play(match, won[x], won[y], stage)

    out = pd.DataFrame({"Team": TEAMS, "Group": [g for g in GROUPS for _ in range(4)],
                        "Elo": elo, "Avg points": points_sum / n, "Win group": rank_sum[:, 0] / n})
    for s in STAGES:
        out[s] = counts[s] / n
    out["Champion SE"] = np.sqrt(out.Champion * (1 - out.Champion) / n)
    return out.sort_values("Champion", ascending=False).reset_index(drop=True)
