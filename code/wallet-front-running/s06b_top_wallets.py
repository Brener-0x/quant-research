"""Section 6. Which taker wallets carry the impact (work/pass2/bursts, 150 days).

Taker event = burst with a taker share >= 50 % and at least 0.5 minute of volume (single large orders included).
Unbiased move = side x (last trade at end + 5 min / last trade before its first fill - 1), bp, capped at +-500: what
someone in place just before its first fill would collect before costs.
Pairs (wallet, coin) of R2 and R3 ranked by cumulative impact = sum of the moves (number of events x mean move). No
threshold.

    python s06b_top_wallets.py
Output: work/top_pairs.parquet, work/top_wallets.parquet (ranked by cumulative impact).
"""
import numpy as np, pandas as pd
from common import WORK, bp, bot_pairs, pass2_days, show

COLS = ["user", "coin", "side", "t0", "t1", "n_orders", "size", "taker", "notional", "p_pre", "p_post_300s", "pos_before",
        "prev_gap_s", "prev_same_side", "hour", "day"]
V = bot_pairs(("R2", "R3"))
L = []
for d in pass2_days():
    R = pd.read_parquet(WORK / "pass2" / "bursts" / f"{d}.parquet", columns=COLS)
    R = R[R.taker >= .5].merge(V, on=["user", "coin"])
    R["imp"] = R.side * bp(R.p_post_300s, R.p_pre)
    L.append(R.drop(columns=["p_pre", "p_post_300s", "taker"]))
E = pd.concat(L, ignore_index=True); del L
E["duration"] = (E.t1 - E.t0) / 1000

g = E.groupby(["user", "coin"])
P = g.agg(cls=("cls", "first"), type=("type", "first"), events=("imp", "size"), days=("day", "nunique"), imp_mean=("imp", "mean"),
          imp_cum=("imp", "sum"), pos=("imp", lambda s: 100 * (s > 0).mean()), sliced=("n_orders", lambda s: 100 * (s >= 6).mean()),
          notional=("notional", "sum"), size_med=("notional", "median"), reduces=("pos_before", lambda s: 100 * (s < 0).mean())).reset_index()
d = E.groupby(["user", "coin", "day"]).imp.mean().groupby(["user", "coin"])
P["t_days"] = (d.mean() / d.std() * np.sqrt(d.count())).reindex(pd.MultiIndex.from_frame(P[["user", "coin"]])).to_numpy()
P = P.sort_values("imp_cum", ascending=False).reset_index(drop=True); P["rank"] = P.index + 1
P.to_parquet(WORK / "top_pairs.parquet", index=False)
tot = P.imp_cum.clip(lower=0).sum()
W = P.groupby("user").agg(pairs=("coin", "size"), coins=("coin", lambda s: ", ".join(s.head(6))), types=("type", lambda s: "/".join(sorted(set(s)))),
    events=("events", "sum"), imp_cum=("imp_cum", "sum"), notional=("notional", "sum"), size_med=("size_med", "median"),
    days=("days", "max")).sort_values("imp_cum", ascending=False)
W["imp_mean"] = W.imp_cum / W.events; W["notional"] = W.notional / 1e6
W = W.reset_index(); W["rank"] = W.index + 1
W.to_parquet(WORK / "top_wallets.parquet", index=False)

show()
print(f"{len(P):,} R2/R3 pairs with a taker event, {len(W)} wallets, {E.day.nunique()} days; positive cumulative impact {tot:,.0f} bp")
print("share of the top 10 / 20 / 40 pairs:", *(f"{100 * P.imp_cum.head(n).sum() / tot:.1f} %" for n in (10, 20, 40)))
print("share of the top 10 / 20 wallets:", *(f"{100 * W.imp_cum.head(n).sum() / tot:.1f} %" for n in (10, 20)))
W["share_%"] = 100 * W.imp_cum / tot
print("\nWallets by rank (notional in M$, size_med = median event in $):")
print(W.head(30)[["rank", "types", "pairs", "events", "days", "imp_mean", "share_%", "notional", "size_med", "coins"]].to_string(index=False))
print("\nPairs of the top 20 wallets: coins per wallet", W.head(20).pairs.min(), "to", W.head(20).pairs.max())
