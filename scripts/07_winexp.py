"""Rebuild data/winprob.parquet from the win expectancy table.

Looks up each play's pre and post game state (data/gamestate.parquet, from 06)
in data/win_expectancy.parquet (from 05). Values are home-team win probability
in percentage points, same units as the old API-based file.

Table limits: innings past 9 use the 9th, score diffs past +/-5 use +/-5.
End states are handled outside the table:
  - 3 outs: the state becomes the start of the next half-inning
  - game over (walk-off, or a final out with the home team ahead/behind) -> 100 or 0
"""
import shutil

import numpy as np
import pandas as pd

from common import DATA, RAW

DIFF_COLS = ["-5", "-4", "-3", "-2", "-1", "Tie", "+1", "+2", "+3", "+4", "+5"]

table = pd.read_parquet(DATA / "win_expectancy.parquet")
WE = table.melt(id_vars=["Inn", "Top/Bot", "Outs", "Runners"], value_vars=DIFF_COLS,
                var_name="col", value_name="we")
WE["diff"] = WE.col.map({c: i - 5 for i, c in enumerate(DIFF_COLS)})
WE = WE.set_index(["Inn", "Top/Bot", "Outs", "Runners", "diff"]).we


def lookup(inning, tb, outs, runners, diff, season):
    """Home win probability (0-1) for one game state; outs may be 3."""
    walk_off = tb == "Bottom" and inning >= 9 and diff > 0
    if walk_off:
        return 1.0
    if outs == 3:
        if tb == "Top":
            if inning >= 9 and diff > 0:        # home leads after top 9+: game over
                return 1.0
            tb = "Bottom"
        else:
            if inning >= 9 and diff != 0:       # bottom 9+ ends with a decision
                return float(diff > 0)
            inning, tb = inning + 1, "Top"
        outs = 0
        # extra innings start with a runner on 2nd from 2020 on
        runners = 2 if inning >= 10 and season >= 2020 else 0
    return WE.get((min(inning, 9), tb, outs, runners, int(np.clip(diff, -5, 5))), np.nan)


if __name__ == "__main__":
    plays = pd.read_parquet(DATA / "plays.parquet")[["play_id", "season"]]
    states = pd.read_parquet(DATA / "gamestate.parquet").merge(plays, on="play_id")
    states = states.rename(columns={"Top/Bot": "tb"})

    before = [lookup(s.inning, s.tb, s.pre_outs, s.pre_runners, s.pre_score_diff, s.season)
              for s in states.itertuples()]
    after = [lookup(s.inning, s.tb, s.post_outs, s.post_runners, s.post_score_diff, s.season)
             for s in states.itertuples()]

    winprob = pd.DataFrame({"play_id": states.play_id,
                            "home_wp_before": np.round(np.array(before) * 100, 1),
                            "home_wp_after": np.round(np.array(after) * 100, 1)})
    winprob["home_wp_added"] = (winprob.home_wp_after - winprob.home_wp_before).round(1)

    missing = winprob[["home_wp_before", "home_wp_after"]].isna().any(axis=1)
    if missing.any():
        print(f"{missing.sum()} plays with a state not in the table (dropped):")
        print(states[missing.values].head(10).to_string())
        winprob = winprob[~missing]

    backup = RAW / "winprob_api.parquet"
    if not backup.exists() and (DATA / "winprob.parquet").exists():
        shutil.copy(DATA / "winprob.parquet", backup)
        print(f"old API-based file backed up to {backup}")
    winprob.to_parquet(DATA / "winprob.parquet", index=False)
    print(f"{len(winprob)} of {len(plays)} plays -> {DATA / 'winprob.parquet'}")
    print(winprob.describe().to_string())
