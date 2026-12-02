"""dWPA for every outfield play -> data/dwpa.csv.

dWPA = the fielding team's win probability on the play minus what an average fielder
would be expected to get on the same ball:

    expected WP = catch_prob * WP if caught + (1 - catch_prob) * WP if missed

    caught:  dWPA = (1 - catch_prob) * wp_swing
    missed:  dWPA =     -catch_prob  * wp_swing

where wp_swing = WP if caught - WP if missed (fielding team, 0-1) comes from 09, with
foul catches handled by 10. Units are wins: summing a player's dWPA gives wins added
compared with an average fielder on the same balls.

Re-centered by season: Statcast's catch_prob runs slightly high (fielders catch ~0.7
points less often than it predicts), so raw dWPA sums to about -10 wins a season and an
average fielder would score below zero. Subtracting each season's mean dWPA per play
makes every season sum to 0, so 0 = an average fielder that season. dwpa_raw keeps the
uncentered value.

A few plays have a small negative wp_swing (e.g. a miss where the fielder still threw a
runner out); they're kept as is, so a strong throw after a miss can earn a little credit.

Also fetches video links for the N best and N worst plays -> data/dwpa_videos.csv:
the Baseball Savant clip (every Statcast play has one) and the MLB highlight when the
game has one tagged with the play (older games often don't).

    python 11_calc.py        # 5 best + 5 worst
    python 11_calc.py 10     # 10 of each; 0 skips the videos

Needs data/plays.parquet and data/counterfactual.parquet (09).
"""
import html
import re
import sys

import numpy as np
import pandas as pd

from common import DATA, get

N_VIDEOS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
SAVANT_VIDEO = "https://baseballsavant.mlb.com/sporty-videos"
GAME_CONTENT = "https://statsapi.mlb.com/api/v1/game/{}/content"


def savant_video(play_id):
    """Savant video page for one play: its title, page URL and clip mp4."""
    page = get(SAVANT_VIDEO, params={"playId": play_id})
    text = html.unescape(page.text)  # titles and some mp4 URLs come HTML-escaped (&#x27;, &#x3D;)
    mp4 = re.search(r"https?://sporty-clips\.mlb\.com/[^\"' ]+\.mp4", text)
    title = re.search(r"<title>(.*?) \|", text, re.S)
    return {"description": " ".join(title.group(1).split()) if title else None,
            "video_page": page.url,
            "video_mp4": mp4.group(0) if mp4 else None}


def highlight_mp4(game_pk, play_id):
    """MLB Stats API highlight mp4 tagged with this play, or None."""
    content = get(GAME_CONTENT.format(game_pk)).json()
    items = (content.get("highlights", {}).get("highlights") or {}).get("items", [])
    for item in items:
        tags = {k.get("value") for k in item.get("keywordsAll", [])}
        if item.get("guid") == play_id or play_id in tags:
            mp4s = [p["url"] for p in item.get("playbacks", []) if p["url"].endswith(".mp4")]
            return mp4s[0] if mp4s else None
    return None


def videos(ranked, n=N_VIDEOS):
    """Video links for the n best and n worst plays of `ranked` (sorted best first)."""
    picks = pd.concat([ranked.head(n).assign(rank="best"), ranked.tail(n).assign(rank="worst")])
    rows = []
    for p in picks.itertuples():
        rows.append({"rank": p.rank, "play_id": p.play_id, "name": p.name, "season": p.season,
                     "dwpa": p.dwpa, **savant_video(p.play_id),
                     "highlight_mp4": highlight_mp4(p.game_pk, p.play_id)})
    return pd.DataFrame(rows)

plays = pd.read_parquet(DATA / "plays.parquet")
cf = pd.read_parquet(DATA / "counterfactual.parquet")

ev = plays.merge(cf, on="play_id", how="inner")  # plays without game state have no counterfactual
ev["dwpa_raw"] = np.where(ev.caught == 1, 1 - ev.catch_prob, -ev.catch_prob) * ev.wp_swing
season_mean = ev.groupby("season").dwpa_raw.transform("mean")
ev["dwpa"] = ev.dwpa_raw - season_mean  # 0 = average fielder that season

out = ev[["play_id", "dwpa", "dwpa_raw"]]
out.to_csv(DATA / "dwpa.csv", index=False)

print(f"{len(out)} plays -> {DATA / 'dwpa.csv'} ({len(plays) - len(out)} plays without a counterfactual)")
by_season = ev.groupby("season").agg(plays=("dwpa", "size"), raw_total=("dwpa_raw", "sum"),
                                     shift_per_play=("dwpa_raw", "mean"), centered_total=("dwpa", "sum"))
by_season["shift_per_play"] *= -1
print("\nre-centering by season (wins):")
print(by_season.round(5).to_string())

cols = ["name", "season", "inning", "Top/Bot", "pre_outs", "pre_runners", "pre_score_diff",
        "caught", "catch_prob", "foul", "wp_swing", "dwpa_raw", "dwpa"]
ranked = ev.sort_values("dwpa", ascending=False)
pd.set_option("display.width", 200)
print("\nbest 5:")
print(ranked.head(5)[cols].round(3).to_string(index=False))
print("\nworst 5:")
print(ranked.tail(5)[cols].round(3).to_string(index=False))

if N_VIDEOS > 0:
    vids = videos(ranked)
    vids.to_csv(DATA / "dwpa_videos.csv", index=False)
    print(f"\nvideos for the {N_VIDEOS} best and worst plays -> {DATA / 'dwpa_videos.csv'}")
    for v in vids.itertuples():
        print(f"\n{v.rank:5s} {v.dwpa:+.3f}  {v.name} ({v.season}): {v.description}")
        print(f"  page:      {v.video_page}")
        print(f"  mp4:       {v.video_mp4}")
        print(f"  highlight: {v.highlight_mp4 if pd.notna(v.highlight_mp4) else 'none'}")
