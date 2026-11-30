"""Section 4. The same bursts measured without the bid-ask bias (work/pass2/bursts).

Every reference price is a market trade (random side of the book), never one of the wallet's own fills. Moves in its
direction, in bp, capped at +-500; t = mean of daily means over its standard error, days with at least one burst.
1. Bursts of at least 0.5 minute of volume, by class x taker x slicing: side x (p_post_d / p_pre - 1) for
   d = 1 s, 60 s, 300 s, 1800 s; "after" = p_post_300s against p_post_1s (does the price come back?). The biased
   version on its own last fill (p_t1) is shown next to it.
2. Maker bursts by size: during = p_post_1s against p_pre; rebound = p_post_300s and p_post_1800s against p_post_1s.

    python s04d_unbiased.py
"""
import numpy as np, pandas as pd
from common import WORK, bp, bot_pairs, group_sums, group_final, pass2_days, show

SLICE_B, SLICE = [0, 1, 5, 20, np.inf], ["1", "2-5", "6-20", ">20"]
SIZE_B, SIZE = [.5, 2, 10, np.inf], ["0.5-2", "2-10", ">=10"]
V = bot_pairs()
V1 = ["own_fill", "tot_1s", "tot_60s", "tot_300s", "tot_1800s", "after_300s"]
V4 = ["during", "reb_300s", "reb_1800s"]
A1, A4 = [], []
days = pass2_days()
for i, d in enumerate(days, 1):
    R = pd.read_parquet(WORK / "pass2" / "bursts" / f"{d}.parquet").merge(V, on=["user", "coin"])
    s = R.side.to_numpy()
    R["is_taker"] = R.taker >= .5
    R["slicing"] = pd.cut(R.n_orders, SLICE_B, labels=SLICE); R["size_cl"] = pd.cut(R["size"], SIZE_B, labels=SIZE, right=False)
    R["own_fill"] = s * bp(R.p_t1, R.p_pre)                        # biased: the wallet's own last fill
    for k in ("1s", "60s", "300s", "1800s"):
        R[f"tot_{k}"] = s * bp(R[f"p_post_{k}"], R.p_pre)
    R["after_300s"] = s * bp(R.p_post_300s, R.p_post_1s)
    A1.append(group_sums(R, ["cls", "is_taker", "slicing"], V1).assign(day=d).set_index("day", append=True))
    M = R[~R.is_taker].copy()
    M["during"] = M.tot_1s; M["reb_300s"] = M.after_300s; M["reb_1800s"] = M.side * bp(M.p_post_1800s, M.p_post_1s)
    A4.append(group_sums(M, ["cls", "size_cl"], V4).assign(day=d).set_index("day", append=True))
    if i % 25 == 0:
        print(f"{i}/{len(days)}", flush=True)

show()
print(f"\n{len(days)} days ({days[0]} -> {days[-1]})")
T1 = group_final(A1, ["cls", "is_taker", "slicing"], V1); T1.to_parquet(WORK / "unbiased_bursts.parquet")
print("\n1. Unbiased move of bursts >= 0.5 minute of volume (bp):\n",
      T1[["n", "days", "own_fill"] + [c for v in V1[1:] for c in (v, "t_" + v)] + ["pos_tot_300s"]].to_string())
T4 = group_final(A4, ["cls", "size_cl"], V4); T4.to_parquet(WORK / "unbiased_makers.parquet")
print("\n2. Maker bursts: move against them while they fill, and rebound (bp):\n", T4.to_string())
