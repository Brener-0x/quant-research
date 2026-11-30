"""Section 5. Following instead of anticipating (work/pass2). Criterion for both tests, written before the computation:
what a follower collects has to exceed the perp fees of a taker entry and a maker exit (6 bp).

1. Very large single taker orders (one oid of at least 2 minutes of volume, taker share >= 50 %): the whole move
   (p_pre -> end + 5 min) and what a follower entering at the last trade 0.5 s after the order (variant 2 s) collects
   at exits of 5 s ... 1800 s, by class, market type and size.
2. A burst seen at its k-th order, using nothing from the future: k same-side orders less than 60 s apart, at least
   0.5 minute of volume in total, and at least half of the k orders taken. Entry = last trade at t1_k + 0.5 s
   (variant + 2 s); exits = last trade at the end of the burst + 60 s (a usable rule: 60 s without an order is the
   burst's own end) and + 300 s; already done = entry against p_pre; share of bursts with at least 5 more orders.

    python s05_follow.py
"""
import numpy as np, pandas as pd
from common import WORK, bp, bot_pairs, group_sums, group_final, pass2_days, show

KS = [2, 3, 4, 5, 6, 8, 10, 15, 20, 30]
V = bot_pairs()
V2 = ["done", "g60_500", "g300_500", "g60_2s", "more5"]
V3 = ["tot_300s", "f_5s", "f_30s", "f_60s", "f_300s", "f_1800s", "f2_300s"]
A2, A3 = [], []
days = pass2_days()
for i, d in enumerate(days, 1):
    R = pd.read_parquet(WORK / "pass2" / "bursts" / f"{d}.parquet",
                        columns=["r", "user", "coin", "side", "notional", "size", "n_orders", "p_pre", "p_post_60s", "p_post_300s"])
    R = R.merge(V, on=["user", "coin"])
    G = pd.read_parquet(WORK / "pass2" / "burst_orders" / f"{d}.parquet")
    G = G.merge(R[["r", "cls", "type", "side", "notional", "size", "n_orders", "p_pre", "p_post_60s", "p_post_300s"]]
                .rename(columns={"notional": "notional_burst"}), on="r")
    vmin = G.notional_burst / G["size"]
    G = G.sort_values(["r", "k"]); grp = G.groupby("r")
    G["cum_size"] = grp.notional.cumsum() / vmin
    G["taker_cum"] = grp.taker.cumsum() / G.k
    E = G[G.k.isin(KS) & (G.cum_size >= .5) & (G.taker_cum >= .5)].copy(); s = E.side.to_numpy()
    E["done"] = s * bp(E.p_follow_500ms, E.p_pre)
    E["g60_500"] = s * bp(E.p_post_60s, E.p_follow_500ms); E["g300_500"] = s * bp(E.p_post_300s, E.p_follow_500ms)
    E["g60_2s"] = s * bp(E.p_post_60s, E.p_follow_2s)
    E["more5"] = (E.n_orders >= E.k + 5).astype(float) - 1e-9                 # share in % through "> 0"
    A2.append(group_sums(E, ["cls", "type", "k"], V2).assign(day=d).set_index("day", append=True))

    X = pd.read_parquet(WORK / "pass2" / "large" / f"{d}.parquet").merge(V, on=["user", "coin"])
    X = X[X.taker >= .5].copy(); s = X.side.to_numpy(); X["size_cl"] = np.where(X["size"] >= 10, ">=10", "2-10")
    X["tot_300s"] = s * bp(X.p_post_300s, X.p_pre)
    for k in ("5s", "30s", "60s", "300s", "1800s"):
        X[f"f_{k}"] = s * bp(X[f"p_post_{k}"], X.p_follow_500ms)
    X["f2_300s"] = s * bp(X.p_post_300s, X.p_follow_2s)
    A3.append(group_sums(X, ["cls", "type", "size_cl"], V3).assign(day=d).set_index("day", append=True))
    if i % 25 == 0:
        print(f"{i}/{len(days)}", flush=True)

show()
T3 = group_final(A3, ["cls", "type", "size_cl"], V3); T3.to_parquet(WORK / "follow_large.parquet")
print("\n1. Large single taker orders, follower at + 0.5 s (bp):\n",
      T3[["n", "days", "tot_300s"] + [c for v in V3[1:] for c in (v, "t_" + v)] + ["pos_f_300s"]].to_string())
T2 = group_final(A2, ["cls", "type", "k"], V2); T2["more5"] = T2.pos_more5; T2.to_parquet(WORK / "follow_bursts.parquet")
print("\n2. Following a burst after its k-th order (bp; more5 in %):\n",
      T2[["n", "days", "done", "g60_500", "t_g60_500", "pos_g60_500", "g300_500", "t_g300_500", "g60_2s", "more5"]].to_string())
