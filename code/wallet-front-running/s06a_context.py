"""Section 6. Context before the taker bursts of R2 and R3 (work/pass2/bursts), descriptive.

Trend = the coin's move over the 5 min before the burst's first order, in its direction; activity = the size of that
move, unsigned; volume = the coin's volume over those 5 min in minutes of its mean volume. Unbiased move after the
burst (p_pre -> end + 60 s and + 300 s) by quintile of each, and the wallet's position before the burst.

    python s06a_context.py
"""
import numpy as np, pandas as pd
from common import WORK, bp, bot_pairs, pass2_days, show

SLICE_B, SLICE = [0, 1, 5, 20, np.inf], ["1", "2-5", "6-20", ">20"]
V = bot_pairs(("R2", "R3"))
L = []
for d in pass2_days():
    R = pd.read_parquet(WORK / "pass2" / "bursts" / f"{d}.parquet").merge(V, on=["user", "coin"])
    R = R[R.taker >= .5].copy(); s = R.side.to_numpy()
    R["slicing"] = pd.cut(R.n_orders, SLICE_B, labels=SLICE)
    R["tot_60s"] = s * bp(R.p_post_60s, R.p_pre); R["tot_300s"] = s * bp(R.p_post_300s, R.p_pre)
    L.append(R[["cls", "slicing", "ret_5m", "vol_5m", "pos_before", "prev_gap_s", "prev_same_side", "tot_60s", "tot_300s"]])
X = pd.concat(L, ignore_index=True)
show()
print("Share of bursts that reduce / add to the wallet's position (%):")
print(X.groupby(["cls", "slicing"], observed=True).pos_before.agg(add=lambda s: 100 * (s > 0).mean(),
      reduce=lambda s: 100 * (s < 0).mean()).to_string())
print("\nMedian 5-min volume before (minutes of mean volume):")
print(X.groupby(["cls", "slicing"], observed=True).vol_5m.median().unstack(0).to_string())
X["trend5"] = pd.qcut(X.ret_5m.rank(method="first"), 5, labels=["Q1 against", "Q2", "Q3", "Q4", "Q5 with it"])
print("\nUnbiased move by the trend of the 5 min before (all taker bursts):")
print(X.groupby(["trend5", "cls"], observed=True).agg(bursts=("tot_60s", "size"), trend_med=("ret_5m", "median"),
      end_60s=("tot_60s", "mean"), end_300s=("tot_300s", "mean")).to_string())
S = X[X.slicing.isin(["6-20", ">20"])].copy()
S["activity5"] = pd.qcut(X.ret_5m.abs().rank(method="first"), 5, labels=["A1 calm", "A2", "A3", "A4", "A5 strong"])[S.index]
print("\nUnbiased move by the activity of the 5 min before (bursts of at least 6 orders):")
print(S.groupby(["activity5", "cls"], observed=True).agg(bursts=("tot_60s", "size"), end_60s=("tot_60s", "mean"),
      end_300s=("tot_300s", "mean")).to_string())
