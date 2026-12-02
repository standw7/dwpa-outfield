"""Counterfactual win probability and wp_swing for every play -> data/counterfactual.parquet.

For each play, estimate the fielding team's win probability if the play had gone the
other way (a catch that dropped, or a miss that was caught). The estimate comes from real
plays with the opposite outcome ("donors") in the same group: outs, runners, fielder
position and landing zone. We take the donors' mix of results (outs added, runners left
on base, runs scored), apply each one to this play's inning and score, look it up in the
Tango win expectancy table, and average:

    wp_swing = WP if caught - WP if missed      (fielding team, 0-1)

If a group has fewer than MIN_N donors, the play falls back to the next, coarser level
in LEVELS. Position is in every level, so a ball to LF never borrows from RF.

Both outcomes use the Tango table (the actual outcome comes from data/winprob.parquet,
made by 07 from the same table), so model disagreement doesn't leak into the swing.

Foul-territory catches (flagged by 10 from the play description) are the exception: a
dropped foul isn't a hit, the at-bat just continues, so their "if missed" WP is the WP
before the play. (Dropped fouls themselves never end an at-bat, so they aren't in the data.)

The script also ranks which play features matter, with a leave-one-out (LOO) check:
predict each play's own after-play WP from the other plays in its group with the same
outcome (leaving the play itself out). Lower error = the grouping explains more of what
happens on a play. Features are added one at a time by forward selection, starting from
outs + runners, until the error stops improving.

Needs data/plays.parquet with game state (08), data/winprob.parquet (07) and
data/foul.parquet (10).
"""
import importlib
from functools import lru_cache

import numpy as np
import pandas as pd

from common import DATA

lookup = lru_cache(maxsize=None)(importlib.import_module("07_winexp").lookup)

MIN_N = 15  # fewest donors a group needs before falling back (best RMSE in the LOO check)

TRANS = ["d_outs", "post_runners", "runs"]           # what happened on a play
CTX = ["inning", "tb", "pre_outs", "pre_score_diff", "season"]  # what a result is applied to

O, R = "pre_outs", "pre_runners"
# finest first, dropping the least useful detail at each step
LEVELS = [[O, R, "pos", "depth_fine", "wall", "side"],
          [O, R, "pos", "depth_fine", "wall"],
          [O, R, "pos", "depth", "wall"],
          [O, R, "pos", "depth"],
          [O, R, "pos", "depth2"],
          [O, R, "pos"]]

# candidate features for the LOO ranking. Continuous ones get 4 quantile bins each (load()),
# so every feature has about the same resolution. Left out on purpose: ids, stars (= binned
# catch_prob), and caught / post_* (they ARE the outcome, so they'd leak the answer).
FEATURES = {
    "pos": "fielder position (LF/CF/RF)",
    "depth_q": "landing distance from home plate",
    "angle_q": "spray angle of landing spot",
    "wall": "at the wall",
    "back": "fielder going back",
    "side": "landed toward the line or the gap, vs fielder's start",
    "hang_q": "opportunity (hang) time",
    "cp_q": "catch probability",
    "dist_q": "distance the fielder had to cover",
    "speed_q": "fielder sprint speed",
    "inn_q": "inning",
    "score_q": "score, batting team's side",
    "season": "season",
}


def load():
    """Plays with game state, Tango WP, observed transition and grouping columns."""
    plays = pd.read_parquet(DATA / "plays.parquet")
    winprob = pd.read_parquet(DATA / "winprob.parquet")
    ev = plays.merge(winprob, on="play_id").dropna(subset=["pre_outs"]).copy()
    ev["tb"] = ev["Top/Bot"]
    for c in ["inning", "pre_outs", "post_outs", "pre_runners", "post_runners",
              "pre_score_diff", "post_score_diff"]:
        ev[c] = ev[c].astype(int)

    # transition actually observed on each play
    sign = np.where(ev.tb == "Top", -1, 1)  # batting team's runs move home diff by -1 (top) / +1 (bottom)
    ev["d_outs"] = ev.post_outs - ev.pre_outs
    ev["runs"] = (ev.post_score_diff - ev.pre_score_diff) * sign

    # landing zone: distance from home plate, and which side of the fielder it landed on
    dist = np.hypot(ev.land_x_ft, ev.land_y_ft)
    ev["depth_fine"] = pd.cut(dist, [0, 225, 250, 275, 300, 325, 350, 375, np.inf], labels=False)  # 25 ft
    ev["depth"] = pd.cut(dist, [0, 250, 300, 350, np.inf], labels=False)                           # 50 ft
    ev["depth2"] = pd.cut(dist, [0, 300, np.inf], labels=False)                                    # shallow / deep
    ev["side"] = np.sign(ev.land_x_ft - ev.start_x_ft)  # toward the RF line (+) or LF line (-) of the fielder's start

    # 4 quantile bins for the continuous features in the LOO ranking (-1 = missing)
    def q4(s):
        return pd.qcut(s, 4, labels=False, duplicates="drop").fillna(-1).astype(int)
    ev["depth_q"] = q4(dist)
    ev["angle_q"] = q4(np.degrees(np.arctan2(ev.land_x_ft, ev.land_y_ft)))
    ev["hang_q"] = q4(ev.opp_time_s)
    ev["cp_q"] = q4(ev.catch_prob)
    ev["dist_q"] = q4(ev.distance_ft)
    ev["speed_q"] = q4(ev.sprint_speed_fps)
    ev["inn_q"] = q4(ev.inning)
    ev["score_q"] = q4(ev.pre_score_diff * sign)

    # before and actual outcome, fielding team's side (home fields in the top half)
    home_before, home_after = ev.home_wp_before / 100, ev.home_wp_after / 100
    ev["field_wp_before"] = np.where(ev.tb == "Top", home_before, 1 - home_before)
    ev["field_wp_actual"] = np.where(ev.tb == "Top", home_after, 1 - home_after)

    # catches in foul territory (10)
    foul = pd.read_parquet(DATA / "foul.parquet")
    ev["foul"] = ev.play_id.isin(foul.play_id[foul.foul])
    return ev


def fielding_wp(x):
    """Fielding team's WP after applying each row's transition (d_outs, post_runners, runs) to its context."""
    x = x.copy()
    x["outs"] = x.pre_outs + x.d_outs
    x["diff"] = x.pre_score_diff + x.runs * np.where(x.tb == "Top", -1, 1)
    cols = ["inning", "tb", "outs", "post_runners", "diff", "season"]
    states = x[cols].drop_duplicates()
    states["home_wp"] = [lookup(*s) for s in states.itertuples(index=False)]
    x = x.merge(states, on=cols)
    return x.assign(wp=np.where(x.tb == "Top", x.home_wp, 1 - x.home_wp))


def grouped(targets, pool, levels, min_n, loo=False):
    """For each target play, its group's transition counts at the finest level with enough plays.

    Returns one row per (target play, transition) with `cnt` and the group size `n`.
    With loo=True, the pool includes the target itself, so it needs min_n others.
    """
    out, remaining = [], targets
    for i, keys in enumerate(levels):
        last = i == len(levels) - 1
        ok = remaining.merge(pool.groupby(keys).size().rename("n").reset_index(), on=keys)
        need = min_n + loo
        ok = ok[ok.n >= need] if not last else ok[ok.n > int(loo)]
        cnt = pool.groupby(keys + TRANS).size().rename("cnt").reset_index()
        cols = list(dict.fromkeys(["play_id", "n", "field_wp_actual"] + CTX + keys))
        out.append(ok[cols].merge(cnt, on=keys).assign(level=i))
        remaining = remaining[~remaining.play_id.isin(ok.play_id)]
    if len(remaining):
        print(f"  {len(remaining)} plays with no group")
    return pd.concat(out)


def swing(ev, min_n=MIN_N, levels=LEVELS):
    """WP if caught / if missed and wp_swing for every play."""
    parts = []
    for caught_value in (0, 1):  # donors with this outcome, for plays with the other one
        parts.append(grouped(ev[ev.caught != caught_value], ev[ev.caught == caught_value], levels, min_n))
    x = fielding_wp(pd.concat(parts))
    x["wp"] *= x.cnt / x.n
    by_play = x.groupby("play_id")
    r = pd.DataFrame({"field_wp_cf": by_play["wp"].sum(), "cf_level": by_play["level"].first()})
    r = ev[["play_id", "caught", "foul", "field_wp_before", "field_wp_actual"]].merge(
        r, left_on="play_id", right_index=True)
    caught = r.caught == 1
    # a dropped foul isn't a hit: the at-bat continues, so "if missed" = WP before the play
    foul_catch = caught & r.foul
    r.loc[foul_catch, "field_wp_cf"] = r.field_wp_before
    r.loc[foul_catch, "cf_level"] = -1  # not from donors
    r["wp_if_caught"] = np.where(caught, r.field_wp_actual, r.field_wp_cf)
    r["wp_if_missed"] = np.where(caught, r.field_wp_cf, r.field_wp_actual)
    r["wp_swing"] = r.wp_if_caught - r.wp_if_missed  # what the catch is worth, fielding side
    return r.drop(columns=["caught", "field_wp_before"])


def loo(ev, levels, min_n=MIN_N):
    """Leave-one-out error (WP percentage points) of predicting each play's own outcome from its group."""
    parts = []
    for c in (0, 1):
        pool = ev[ev.caught == c]
        parts.append(grouped(pool, pool, levels, min_n, loo=True).assign(caught=c))
    x = fielding_wp(pd.concat(parts))
    x["wp"] *= x.cnt
    p = x.groupby("play_id").agg(s=("wp", "sum"), n=("n", "first"), actual=("field_wp_actual", "first"),
                                 caught=("caught", "first"), level=("level", "first"))
    p["pred"] = (p.s - p.actual) / (p.n - 1)  # take the play itself back out
    err = (p.pred - p.actual) * 100
    out = {"mae_miss": err[p.caught == 0].abs().mean(), "mae_catch": err[p.caught == 1].abs().mean(),
           "rmse_all": np.sqrt((err ** 2).mean())}
    out.update({f"L{i}": int((p.level == i).sum()) for i in range(len(levels))})
    return out


def rank_features(ev, features=FEATURES, metric="rmse_all"):
    """Forward selection with loo(), starting from outs + runners.

    Each round tries every remaining feature on top of the ones already chosen (falling
    back to the chosen set, then to outs + runners, when a group is too small) and keeps
    the one that lowers `metric` most. Stops when no feature improves it.
    Returns (round 1 = every feature alone, the selection path).
    """
    base = [O, R]
    baseline = loo(ev, [base])
    baseline["plays_grouped"] = baseline.pop("L0")
    path = [{"round": 0, "added": "(outs + runners)", **baseline}]
    chosen, remaining, alone = [], list(features), None
    while remaining:
        fallback = [base + chosen, base] if chosen else [base]
        scores = pd.DataFrame({f: loo(ev, [base + chosen + [f]] + fallback) for f in remaining}).T
        scores = scores.rename(columns={"L0": "plays_grouped"}).drop(columns=["L1", "L2"], errors="ignore")
        if alone is None:
            alone = scores.assign(description=[features[f] for f in scores.index]).sort_values(metric)
        best = scores[metric].idxmin()
        if scores.loc[best, metric] >= path[-1][metric]:
            break
        chosen.append(best)
        remaining.remove(best)
        path.append({"round": len(chosen), "added": best, **scores.loc[best].to_dict()})
        print(f"  round {len(chosen)}: + {best:8s} {metric} = {scores.loc[best, metric]:.4f}")
    path = pd.DataFrame(path).set_index("round")
    path["improvement"] = -path[metric].diff()
    return alone, path


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    ev = load()

    print(f"LOO feature ranking (MIN_N = {MIN_N}, errors in WP percentage points):")
    alone, path = rank_features(ev)
    print("\neach feature alone, on top of outs + runners:")
    print(alone.round(4).to_string())
    print("\nforward selection path:")
    print(path.round(4).to_string(), "\n")

    result = swing(ev)
    result.to_parquet(DATA / "counterfactual.parquet", index=False)
    print(f"{len(result)} plays -> {DATA / 'counterfactual.parquet'}")
    print("plays per grouping level (-1 = foul catch, 'if missed' = WP before the play):")
    print(result.cf_level.value_counts().sort_index().to_string())
    print(result[["wp_if_caught", "wp_if_missed", "wp_swing"]].describe().round(3).to_string())
