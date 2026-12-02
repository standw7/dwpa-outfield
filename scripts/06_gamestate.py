"""Pre/post game state for every play in data/plays.parquet -> data/gamestate.parquet.

State = inning, Top/Bot, outs, runners (0, 1, 12, 23, 123, ...), home score diff.
"Pre" is the state at the moment of the Savant play (so a stolen base earlier in
the same plate appearance is already reflected); "post" is the state at the end
of that plate appearance. One request per game, cached in data/raw/gamestate.
"""
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from tqdm import tqdm

from common import DATA, RAW, get

URL = "https://statsapi.mlb.com/api/v1/game/{}/playByPlay"
FIELDS = ("allPlays,about,inning,isTopInning,result,homeScore,awayScore,count,outs,"
          "runners,movement,originBase,start,end,isOut,details,runner,id,playIndex,"
          "eventType,playEvents,playId,index,base,matchup,postOnFirst,postOnSecond,postOnThird")
CACHE = RAW / "gamestate"
BASES = ("1B", "2B", "3B")
POST_ON = {"1B": "postOnFirst", "2B": "postOnSecond", "3B": "postOnThird"}


def base_code(occupied):
    """{'2B', '3B'} -> 23, empty -> 0"""
    s = "".join(b[0] for b in BASES if b in occupied)
    return int(s) if s else 0


def apply_movements(occ, movements):
    """Move runners for one event. Returns (outs, runs) made on it."""
    final = {}
    for r in movements:
        rid, m = r["details"]["runner"]["id"], r["movement"]
        start = final[rid]["start"] if rid in final else (m.get("originBase") or m.get("start"))
        final[rid] = {"start": start, "end": m.get("end"), "out": m.get("isOut", False)}
    for f in final.values():
        if occ.get(f["start"]) is not None:
            occ.pop(f["start"])
    for rid, f in final.items():
        if not f["out"] and f["end"] in BASES:
            occ[f["end"]] = rid
    outs = sum(f["out"] for f in final.values())
    runs = sum(not f["out"] and f["end"] == "score" for f in final.values())
    return outs, runs


def game_states(plays, play_ids):
    """State rows for the plays in play_ids, from a game's allPlays."""
    rows, prev_half, occ, outs, diff = [], None, {}, 0, 0
    mismatches = 0
    for play in plays:
        about = play["about"]
        inning, tb = about["inning"], "Top" if about["isTopInning"] else "Bottom"
        sign = -1 if tb == "Top" else 1  # runs by the batting team, as home - away
        if (inning, tb) != prev_half:
            occ, outs = {}, 0

        by_index = defaultdict(list)
        for r in play.get("runners", []):
            by_index[r["details"].get("playIndex", 10**6)].append(r)

        found = []
        events = play.get("playEvents", [])
        for i, ev in enumerate(events):
            if ev.get("details", {}).get("eventType") == "runner_placed" and ev.get("base"):
                occ[f"{ev['base']}B"] = ev.get("player", {}).get("id", "placed")
            if ev.get("playId") in play_ids:
                found.append((ev["playId"], outs, base_code(occ), diff))
            o, runs = apply_movements(occ, by_index.pop(i, []))
            outs, diff = outs + o, diff + sign * runs
        for leftover in by_index.values():  # movements not tied to a listed event
            apply_movements(occ, leftover)

        post_outs = play["count"]["outs"]
        post_diff = play["result"]["homeScore"] - play["result"]["awayScore"]
        post_runners = base_code(occ)
        listed = {b for b, key in POST_ON.items() if key in play.get("matchup", {})}
        if post_outs < 3 and listed != set(occ):
            mismatches += 1
            post_runners = base_code(listed)  # trust the API's own end-of-PA runners

        for pid, pre_outs, pre_runners, pre_diff in found:
            rows.append({
                "play_id": pid,
                "inning": inning,
                "Top/Bot": tb,
                "pre_outs": pre_outs,
                "post_outs": post_outs,
                "pre_runners": pre_runners,
                "post_runners": post_runners,
                "pre_score_diff": pre_diff,
                "post_score_diff": post_diff,
            })

        prev_half = (inning, tb)
        occ = {b: True for b in listed} if post_outs < 3 else {}
        outs, diff = post_outs, post_diff
    return rows, mismatches


def fetch(game_pk, play_ids):
    """Game-state rows for our plays in one game (cached)."""
    path = CACHE / f"{game_pk}.json"
    if not path.exists():
        plays = get(URL.format(game_pk), {"fields": FIELDS}).json().get("allPlays", [])
        rows, mismatches = game_states(plays, play_ids)
        path.write_text(json.dumps({"rows": rows, "mismatches": mismatches}))
    return json.loads(path.read_text())


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    by_game = pd.read_parquet(DATA / "plays.parquet").groupby("game_pk").play_id.apply(set)
    with ThreadPoolExecutor(8) as pool:
        results = list(tqdm(pool.map(fetch, by_game.index, by_game), total=len(by_game)))

    states = pd.DataFrame([row for r in results for row in r["rows"]])
    states.to_parquet(DATA / "gamestate.parquet", index=False)
    print(f"{len(states)} of {by_game.map(len).sum()} plays matched; "
          f"{sum(r['mismatches'] for r in results)} PAs where tracked runners "
          f"disagreed with the API (API used)")
