"""Section 4. Aggregate the bursts and large orders of s04a (first measurement, minute closes), 150 days.

Question: do these wallets move the market, by how much, and from what size. No control (a signed move averages 0 at
random) and no selection: everything is kept, broken down, and filtered step by step afterwards.
Per burst: during = last fill against first fill; afterK = minute close (end + K) against the last fill, K = 1, 5, 30;
total5 = during + after5 = what someone positioned before its first fill and leaving 5 min after its end would get.
Breakdown: size (minutes of volume), taker (at least half of its orders taken) or maker, slicing (number of orders).
Per (wallet, coin, cell): means per burst (equal weight) and a day-by-day t statistic of total5. Large single orders
(work/large_orders): same without slicing. Values capped at +-500 bp.

    python s04b_minute_read.py
Output: work/impact_bursts.parquet, work/impact_bursts_wallet.parquet, work/impact_orders.parquet, and the tables.
"""
from math import erfc, sqrt
import numpy as np, pandas as pd
from common import WORK, ANALYSIS, show

SIZE_B, SIZE = [0, .1, .5, 2, 10, np.inf], ["<0.1", "0.1-0.5", "0.5-2", "2-10", ">=10"]
SLICE_B, SLICE = [0, 1, 5, 20, np.inf], ["1", "2-5", "6-20", ">20"]
BIG = ["0.5-2", "2-10", ">=10"]
TAIL3 = 0.5 * erfc(3 / sqrt(2))          # P(t >= 3) under the null, about 1 in 740
CL = pd.read_parquet(WORK / "classes.parquet", columns=["user", "coin", "cls", "type"])


def day_sums(X, keys):
    X = X.assign(total5=X.during + X.after5, total30=X.during + X.after30)
    for c in ("during", "after1", "after5", "after30", "total5", "total30"):
        X[c] = X[c].clip(-500, 500)
    X["p5"] = (X.total5 > 0).astype(np.int32)
    g = X.groupby(keys, observed=True, sort=False)
    A = g.agg(n=("during", "size"), notional=("notional", "sum"), s_dur=("during", "sum"), s_a1=("after1", "sum"),
              s_a5=("after5", "sum"), s_a30=("after30", "sum"), s_t5=("total5", "sum"), s_t30=("total30", "sum"),
              n_a=("after5", "count"), pos_t5=("p5", "sum")).reset_index()
    m = A.s_t5 / A.n_a.replace(0, np.nan)
    A["x"] = m.fillna(0); A["xx"] = A.x ** 2; A["days"] = (A.n_a > 0).astype(int)
    return A


def read(folder, cols, sliced):
    acc = []
    for mo in ANALYSIS:
        parts = []
        for p in sorted((WORK / folder).glob(f"{mo}*.parquet")):
            X = pd.read_parquet(p, columns=cols)
            X["size_cl"] = pd.cut(X["size"], SIZE_B, labels=SIZE, right=False)
            X["is_taker"] = X.taker >= .5
            keys = ["user", "coin", "size_cl", "is_taker"]
            if sliced:
                X["slicing"] = pd.cut(X.n_orders, SLICE_B, labels=SLICE, right=True); keys.append("slicing")
            parts.append(day_sums(X, keys))
        M = pd.concat(parts, ignore_index=True); del parts
        acc.append(M.groupby(keys, observed=True, sort=False).sum(numeric_only=True).reset_index())
        print(f"{folder} {mo}: {len(acc[-1])} rows", flush=True)
    A = pd.concat(acc, ignore_index=True)
    A = A.groupby(keys, observed=True, sort=False).sum(numeric_only=True).reset_index()
    m = A.x / A.days; var = (A.xx - A.days * m * m) / (A.days - 1)
    A["t5"] = np.where(A.days > 2, m / np.sqrt(var.clip(lower=1e-12) / A.days), np.nan)
    return A.merge(CL, on=["user", "coin"], how="left")


def table(X, keys):
    g = X.groupby(keys, observed=True).agg(n=("n", "sum"), bn=("notional", lambda s: s.sum() / 1e9), na=("n_a", "sum"),
        sd=("s_dur", "sum"), a1=("s_a1", "sum"), a5=("s_a5", "sum"), a30=("s_a30", "sum"), t5=("s_t5", "sum"),
        t30=("s_t30", "sum"), p5=("pos_t5", "sum"))
    return pd.DataFrame({"bursts": g.n, "bn_usd": g.bn, "during": g.sd / g.n, "+1": g.a1 / g.na, "+5": g.a5 / g.na,
                         "+30": g.a30 / g.na, "total5": g.t5 / g.na, "total30": g.t30 / g.na, "pos5_%": 100 * g.p5 / g.na})


if __name__ == "__main__":
    base = ["user", "coin", "notional", "size", "taker", "during", "after1", "after5", "after30"]
    R = read("bursts", base + ["n_orders"], True); R.to_parquet(WORK / "impact_bursts.parquet", index=False)
    W = read("bursts", base, False); W.to_parquet(WORK / "impact_bursts_wallet.parquet", index=False)
    O = read("large_orders", base, False); O.to_parquet(WORK / "impact_orders.parquet", index=False)
    show()
    print("\nA. Bursts by class, taker or maker, size (bp):\n", table(R, ["cls", "is_taker", "size_cl"]).to_string())
    print("\nB. Slicing: taker bursts of at least 0.5 minute of volume, by number of orders (bp):\n",
          table(R[R.is_taker & R.size_cl.isin(BIG)], ["cls", "slicing"]).to_string())
    print("\nC. Large single orders (one oid of at least 2 minutes of volume) (bp):\n",
          table(O[O.size_cl.isin(["2-10", ">=10"])], ["cls", "is_taker", "size_cl"]).to_string())

    G = W[W.size_cl.isin(BIG)].copy(); G["total5"] = G.s_t5 / G.n_a.replace(0, np.nan)
    steps = [("all", G.n > 0), (">= 20 days", G.days >= 20), ("+ total5 > 0", (G.days >= 20) & (G.total5 > 0)),
             ("+ t5 >= 3", (G.days >= 20) & (G.total5 > 0) & (G.t5 >= 3)), ("+ t5 >= 5", (G.days >= 20) & (G.total5 > 0) & (G.t5 >= 5))]
    print("\nD. Funnel by (wallet, coin, size, taker), size >= 0.5 (counted, nothing dropped):")
    for lab, m in steps:
        S = G[m]
        print(f"  {lab:14s} cells {len(S):>7,}  pairs {S.drop_duplicates(['user', 'coin']).shape[0]:>6,}  wallets {S.user.nunique():>4}"
              f"  taker/maker {int(S.is_taker.sum()):,}/{int((~S.is_taker).sum()):,}"
              f"  by type {S.drop_duplicates(['user', 'coin']).type.value_counts().to_dict()}")
    print(f"  expected by chance at t >= 3 (one-sided tail {100 * TAIL3:.3f} %): about {len(G) * TAIL3:.0f} of {len(G):,} cells")

    print("\nMaker bursts at equal size (bp): during, after 5 min, total5, % winning\n",
          table(R[~R.is_taker], ["size_cl", "cls"])[["during", "+5", "total5", "pos5_%"]].unstack("cls").to_string())
    H = W[W.size_cl.isin(BIG) & (W.days >= 20)]
    print("\nRegular cells (>= 20 days, size >= 0.5): positive (t >= 3) and negative (t <= -3)")
    print(H.groupby(["cls", "is_taker"]).t5.agg(cells="size", t_ge3=lambda s: int((s >= 3).sum()), t_ge5=lambda s: int((s >= 5).sum()),
                                                 t_le_3=lambda s: int((s <= -3).sum()), t_le_5=lambda s: int((s <= -5).sum())).to_string())
    V = pd.read_parquet(WORK / "classes.parquet")
    print("\nMarkout of fills on perps, volume-weighted, before fees (bp):")
    for c in ("R1", "R2", "R3"):
        S = V[(V.cls == c) & (V.type == "perp")]
        print(f"  {c}: 1 min {(S.imp1_bp * S.vol).sum() / S.vol.sum():.2f}  5 min {(S.imp5_bp * S.vol).sum() / S.vol.sum():.2f}")
