"""Flag catches made in foul territory -> data/foul.parquet.

A dropped foul ball isn't a hit: the at-bat just continues. So for a foul catch, 09's
"if missed" win probability should be the WP before the play, not one borrowed from fair
balls that fell in. Landing coordinates are rounded to 10 ft, so the angle alone can't
tell foul from fair near the lines (fair catches show up out to ~47 degrees). Instead we
use the MLB play description, which says "... in foul territory." for these plays.

Only games with a caught ball landing more than ANGLE degrees from center are fetched
(one request per game). Each game's cache holds the description of every outfield play
in it, so changing ANGLE later only downloads the new games. Cached in data/raw/descriptions.
"""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from tqdm import tqdm

from common import DATA, RAW, get

URL = "https://statsapi.mlb.com/api/v1/game/{}/playByPlay"
FIELDS = "allPlays,result,description,playEvents,playId"
CACHE = RAW / "descriptions"
ANGLE = 40  # degrees from center; no foul catch showed up below 45 in a 72-play sample
FOUL = "in foul territory"


def fetch(game_pk, play_ids):
    """{play_id: description} for our plays in one game (cached)."""
    path = CACHE / f"{game_pk}.json"
    if not path.exists():
        rows = {ev["playId"]: play.get("result", {}).get("description", "")
                for play in get(URL.format(game_pk), {"fields": FIELDS}).json().get("allPlays", [])
                for ev in play.get("playEvents", [])
                if ev.get("playId") in play_ids}
        path.write_text(json.dumps(rows))
    return json.loads(path.read_text())


if __name__ == "__main__":
    plays = pd.read_parquet(DATA / "plays.parquet")
    plays["angle"] = np.degrees(np.arctan2(plays.land_x_ft, plays.land_y_ft)).abs()
    candidates = plays[(plays.caught == 1) & (plays.angle > ANGLE)].copy()

    CACHE.mkdir(parents=True, exist_ok=True)
    by_game = plays[plays.game_pk.isin(candidates.game_pk)].groupby("game_pk").play_id.apply(set)
    with ThreadPoolExecutor(8) as pool:
        results = list(tqdm(pool.map(fetch, by_game.index, by_game), total=len(by_game)))
    desc = {pid: d for game in results for pid, d in game.items()}

    candidates["description"] = candidates.play_id.map(desc)
    candidates["foul"] = candidates.description.str.contains(FOUL, case=False, na=False)
    out = candidates[["play_id", "angle", "description", "foul"]]
    out.to_parquet(DATA / "foul.parquet", index=False)

    missing = out.description.isna().sum()
    print(f"{len(out)} catches past {ANGLE} deg in {len(by_game)} games -> {DATA / 'foul.parquet'}")
    print(f"{out.foul.sum()} in foul territory, {missing} without a description")
    bands = pd.cut(out.angle, [ANGLE, 42, 44, 45, 46, 47, 48, 50, 90])
    print(out.groupby(bands, observed=True).foul.agg(catches="size", foul="sum", share="mean").round(3).to_string())
