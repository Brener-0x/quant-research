"""Write the tables of results/ from the derived tables in work/. No wallet address and no trade timestamp: wallets
are identified by their rank in the cumulative-impact ranking (Section 6) and by entity letter.

    python s10_export_results.py
"""
import numpy as np, pandas as pd
from common import WORK, HERE

R = HERE / "results"; R.mkdir(exist_ok=True)
C = pd.read_parquet(WORK / "classes.parquet")
C.groupby(["cls", "type"]).agg(pairs=("user", "size"), wallets=("user", "nunique"), volume_usd=("vol", "sum"),
                               share_median=("share", "median"), excess_bp_median=("exc5_bp", "median"),
                               t5_ge_3=("t5", lambda s: int((s >= 3).sum()))).round(4).to_csv(R / "classes.csv")
pd.read_parquet(WORK / "unbiased_bursts.parquet").round(4).to_csv(R / "unbiased_bursts.csv")
pd.read_parquet(WORK / "unbiased_makers.parquet").round(4).to_csv(R / "unbiased_makers.csv")
pd.read_parquet(WORK / "follow_large.parquet").round(4).to_csv(R / "follow_large_orders.csv")
pd.read_parquet(WORK / "follow_bursts.parquet").round(4).to_csv(R / "follow_bursts.csv")

W = pd.read_parquet(WORK / "top_wallets.parquet")
tot = pd.read_parquet(WORK / "top_pairs.parquet").imp_cum.clip(lower=0).sum()
W = W.assign(share_pct=100 * W.imp_cum / tot)[["rank", "types", "pairs", "events", "days", "imp_mean", "imp_cum", "share_pct",
                                                "notional", "size_med"]]
W.round(4).to_csv(R / "wallet_ranking.csv", index=False)

E = pd.read_parquet(WORK / "leadlag" / "top20_events.parquet")
cols = ["rank", "entity", "who", "coin", "day", "side", "n_orders", "gap", "bin_before", "hl_5", "bin_5", "hl_30", "bin_30", "hl_300", "bin_300"]
E[cols].round(4).to_csv(R / "top20_takes.csv", index=False)

A = pd.read_parquet(WORK / "leadlag" / "all_events.parquet")
top = pd.read_parquet(WORK / "top_wallets.parquet")
ranks = dict(zip(top.user, top["rank"]))
A["wallet_rank"] = A.user.map(ranks)
g = A.groupby("user")
Wt = pd.DataFrame({"wallet_rank": g.wallet_rank.first(), "takes": g.size(), "coins": g.coin.nunique(), "gap": g.gap.mean(),
                   "own_30": g.own_30.mean(), "own_300": g.own_300.mean(), "hl_300": g.hl_300.mean()})
Wt["t_own_300"] = g.own_300.apply(lambda s: s.mean() / s.std() * np.sqrt(len(s)) if len(s) > 2 else np.nan)
Wt.sort_values("takes", ascending=False).reset_index(drop=True).round(4).to_csv(R / "all_wallets_leadlag.csv", index=False)
pd.read_parquet(WORK / "leadlag" / "leader_by_coin.parquet").round(4).to_csv(R / "leader_by_coin.csv")
print("results/ written:", sorted(p.name for p in R.glob("*.csv")))
