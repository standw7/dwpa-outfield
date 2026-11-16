"""Win expectancy table (Tango) -> data/win_expectancy.parquet.

Downloads https://tangotiger.net/we.html by default; pass a local HTML file
(and optionally an output path) to parse that instead.
"""
import sys
from html.parser import HTMLParser

import pandas as pd

from common import DATA, get

URL = "https://tangotiger.net/we.html"
src = sys.argv[1] if len(sys.argv) > 1 else None
dst = sys.argv[2] if len(sys.argv) > 2 else DATA / "win_expectancy.parquet"


class TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.row, self.cell = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in ("td", "th") and self.row is not None:
            self.cell = ""

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.row.append(self.cell.strip())
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data


p = TableParser()
if src:
    with open(src, encoding="latin-1") as f:
        p.feed(f.read())
else:
    p.feed(get(URL).content.decode("latin-1"))

header = p.rows[0]
data = [r for r in p.rows if r != header]  # drop repeated header rows
df = pd.DataFrame(data, columns=header)

RUNNERS = {
    "Empty": 0, "1B only": 1, "2B only": 2, "3B only": 3,
    "1B & 2B": 12, "1B & 3B": 13, "2B & 3B": 23, "Loaded": 123,
}
unknown = set(df["Runners"]) - set(RUNNERS)
assert not unknown, f"unmapped runner values: {unknown}"
df["Runners"] = df["Runners"].map(RUNNERS).astype("int64")

df["Inn"] = df["Inn"].astype("int64")
df["Outs"] = df["Outs"].astype("int64")
for c in header[4:]:
    df[c] = pd.to_numeric(df[c].replace("", None), errors="raise").astype("float64")

df.to_parquet(dst, index=False)
print(df.shape)
print(df.dtypes)
