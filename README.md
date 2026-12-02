# dwpa-outfield

Scripts for pulling outfield play data (2016-2025) from Baseball Savant and win probability from the MLB Stats API.

    uv sync            # or: pip install pandas pyarrow requests tqdm
    cd scripts
    python 01_outfielders.py
    python 02_plays.py
    python 05_tangotable.py    # downloads tangotiger.net/we.html
    python 06_gamestate.py
    python 07_winexp.py
    python 08_add_gamestate.py
    python 04_join.py
    python 10_foul_descriptions.py
    python 09_counterfactual.py
    python 11_calc.py
    python 12_player_rankings.py

Output goes in data/. events.parquet is the main table (one row per play). Downloads are cached in data/raw so you can rerun if something stops. Steps 2 and 6 take about 10 min each.

- 06: pre/post game state (inning, outs, runners, home score diff) for each play -> gamestate.parquet
- 07: win probability before/after each play from the win expectancy table -> winprob.parquet
- 08: adds the game state columns to plays.parquet (re-run it if you re-run 02)
- 04: joins plays and winprob -> events.parquet.
- 10: flags catches made in foul territory, from the MLB play description -> foul.parquet. Run it before 09.
- 09: counterfactual win probability (if the play had gone the other way) and wp_swing = WP if caught - WP if missed, from the fielding team's side on a 0-1 scale -> counterfactual.parquet. Also prints a leave-one-out ranking of which play features matter (forward selection from outs + runners; takes about a minute).
- 11: dWPA per play = (1 - catch_prob) * wp_swing if caught, -catch_prob * wp_swing if missed, in wins vs an average fielder, re-centered so each season sums to 0 -> dwpa.csv. Also fetches video links for the best and worst plays -> dwpa_videos.csv (`python 11_calc.py 10` for 10 of each, 0 to skip)
- 12: player dWPA rankings, all-time and by season, with team(s), 95% confidence intervals on dWPA and on rank, and OAA for comparison -> rankings_all_time.csv, rankings_by_season.csv

03_winprob.py (win probability straight from the MLB API) is no longer part of the pipeline; 07 replaces its output.

Win probability columns are from the home team's point of view, in percentage points.
