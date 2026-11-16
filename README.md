# dwpa-outfield

Scripts for pulling outfield play data (2016-2025) from Baseball Savant and win probability from the MLB Stats API.

    uv sync            # or: pip install pandas pyarrow requests tqdm
    cd scripts
    python 01_outfielders.py
    python 02_plays.py
    python 05_tangotable.py <tango_table.html> ../data/win_expectancy.parquet
    python 06_gamestate.py
    python 07_winexp.py
    python 08_add_gamestate.py
    python 04_join.py

Output goes in data/. events.parquet is the main table (one row per play). Downloads are cached in data/raw so you can rerun if something stops. Steps 2 and 6 take about 10 min each.

- 06: pre/post game state (inning, outs, runners, home score diff) for each play -> gamestate.parquet
- 07: win probability before/after each play from the win expectancy table -> winprob.parquet
- 08: adds the game state columns to plays.parquet (re-run it if you re-run 02)
- 04: joins plays and winprob -> events.parquet. Run it last.

03_winprob.py (win probability straight from the MLB API) is no longer part of the pipeline; 07 replaces its output.

Win probability columns are from the home team's point of view, in percentage points.
