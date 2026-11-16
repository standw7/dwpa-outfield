"""Append pre/post game state (data/gamestate.parquet, from 06) to data/plays.parquet.

Safe to re-run: any state columns already on plays are replaced, not duplicated.
The original plays file is backed up once to data/raw/plays_original.parquet.
"""
import shutil

import pandas as pd

from common import DATA, RAW

plays = pd.read_parquet(DATA / "plays.parquet")
states = pd.read_parquet(DATA / "gamestate.parquet")

backup = RAW / "plays_original.parquet"
if not backup.exists():
    shutil.copy(DATA / "plays.parquet", backup)
    print(f"original plays backed up to {backup}")

state_cols = [c for c in states.columns if c != "play_id"]
plays = plays.drop(columns=[c for c in state_cols if c in plays.columns])
# left join keeps every play; the few without a state get nulls
plays = plays.merge(states, on="play_id", how="left")
for c in state_cols:
    if plays[c].dtype.kind == "f" and plays[c].notna().all():
        plays[c] = plays[c].astype("int64")
    elif plays[c].dtype.kind == "f":
        plays[c] = plays[c].astype("Int64")  # nullable int where some plays have no state

plays.to_parquet(DATA / "plays.parquet", index=False)
missing = plays[state_cols[0]].isna().sum()
print(f"{len(plays)} plays x {plays.shape[1]} columns ({missing} without game state)")
print(plays[["play_id", *state_cols]].head().to_string(index=False))
