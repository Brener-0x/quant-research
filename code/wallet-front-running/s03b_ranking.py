"""Section 3. Rank every (wallet, coin) pair of the 150 days, then label classes. No threshold: nothing is dropped.

Columns, per (wallet, coin) over the analysis days:
1. size      share = its volume / the coin's volume (each trade has two sides: coin volume = sum of fills / 2)
2. position  max_pos ($, |startPosition| x price) and max_pos / mean daily volume of the coin
3. impact    imp5_bp = move of the price in its direction 5 min after its fills, size-weighted (bp); excess = minus what
             an average wallet of the coin with the same taker/maker mix gets the same day; t5 = t statistic of the daily
             excess (one day = one point); same at 1 min
4. bot       share of fills with a client order id, share through a builder, active UTC hours per active day;
             automated = cloid share >= 0.5 or hours >= 18 (a label, not a filter)
5. roles     TWAP share, liquidation share
Presence: present = active days / days of the sample; months active.
Classes, among the pairs that weigh on their market (>= 1 million dollars traded and >= 1 % of the coin's volume):
  bot = automated; R1 taker share < 30 %, R2 30-70 %, R3 >= 70 %; manual: M1 present >= 30 % of days, M2 below.

    python s03b_ranking.py
Output: work/ranking.parquet (every pair), work/classes.parquet (pairs that weigh on their market).
"""
import numpy as np, pandas as pd
from common import WORK, ANALYSIS, coin_type, show

files = sorted(p for p in (WORK / "daily_pairs").glob("*.parquet") if p.stem[:6] in ANALYSIS)
ND = len(files)
SUMS = ["vol", "vol_t", "imp1", "imp5", "exc1", "exc5", "x1", "xx1", "x5", "xx5", "jp5", "tw", "lq", "n", "n_cl", "n_bu",
        "active_days", "hours"]


def day(p):
    D = pd.read_parquet(p)
    C = D.groupby("coin").agg(no=("notional", "sum"), no_t=("notional_taker", "sum"), i1t=("imp1_taker", "sum"),
                              i1m=("imp1_maker", "sum"), i5t=("imp5_taker", "sum"), i5m=("imp5_maker", "sum"))
    nm = (C.no - C.no_t).replace(0, np.nan); nt = C.no_t.replace(0, np.nan)
    b = {"1t": C.i1t / nt, "1m": C.i1m / nm, "5t": C.i5t / nt, "5m": C.i5m / nm}
    R = pd.DataFrame({"user": D.user, "coin": D.coin, "vol": D.notional, "vol_t": D.notional_taker, "pos": D.max_pos,
                      "tw": D.notional_twap, "lq": D.notional_liq, "n": D.fills, "n_cl": D.fills_cloid, "n_bu": D.fills_builder,
                      "active_days": 1, "hours": D.hours})
    for k in ("1", "5"):
        expected = (D.notional_taker * D.coin.map(b[k + "t"]).fillna(0).to_numpy()
                    + (D.notional - D.notional_taker) * D.coin.map(b[k + "m"]).fillna(0).to_numpy())
        R["imp" + k] = D[f"imp{k}_taker"] + D[f"imp{k}_maker"]
        R["exc" + k] = R["imp" + k] - expected
        x = R["exc" + k] / D.notional * 1e4                                   # daily excess in bp
        R["x" + k] = x; R["xx" + k] = x * x
    R["jp5"] = (R.x5 > 0).astype(np.int32)
    return R, C.no / 2


acc, coin_vol = [], None
for mo in ANALYSIS:
    parts = []
    for p in (q for q in files if q.stem[:6] == mo):
        R, cv = day(p); parts.append(R)
        coin_vol = cv if coin_vol is None else coin_vol.add(cv, fill_value=0)
    M = pd.concat(parts, ignore_index=True); del parts
    agg = {c: "sum" for c in SUMS}; agg["pos"] = "max"
    M = M.groupby(["user", "coin"], sort=False).agg(agg).reset_index(); M["months"] = 1
    acc.append(M); print(f"{mo}: {len(M)} pairs", flush=True)
A = pd.concat(acc, ignore_index=True); del acc
agg = {c: "sum" for c in SUMS + ["months"]}; agg["pos"] = "max"
G = A.groupby(["user", "coin"], sort=False).agg(agg).reset_index(); del A

V = coin_vol
G["share"] = G.vol / G.coin.map(V)
G["max_pos"] = G.pos
G["pos_days"] = G.pos / (G.coin.map(V) / ND)
G["taker_share"] = G.vol_t / G.vol
for k in ("1", "5"):
    G[f"imp{k}_bp"] = G["imp" + k] / G.vol * 1e4
    G[f"exc{k}_bp"] = G["exc" + k] / G.vol * 1e4
    m = G["x" + k] / G.active_days
    var = (G["xx" + k] - G.active_days * m * m) / (G.active_days - 1)
    G[f"t{k}"] = np.where(G.active_days > 1, m / np.sqrt(var.clip(lower=1e-12) / G.active_days), np.nan)
G["days_pos5"] = G.jp5 / G.active_days
G["present"] = G.active_days / ND
G["cloid_share"] = G.n_cl / G.n; G["builder_share"] = G.n_bu / G.n
G["hours_day"] = G.hours / G.active_days; G["fills_day"] = G.n / G.active_days
G["twap_share"] = G.tw / G.vol; G["liq_share"] = G.lq / G.vol
G["automated"] = (G.cloid_share >= 0.5) | (G.hours_day >= 18)
G["type"] = G.coin.map(coin_type)
G = G.sort_values("exc5", ascending=False).reset_index(drop=True)
COL = ["user", "coin", "type", "vol", "share", "taker_share", "max_pos", "pos_days", "imp5_bp", "exc5", "exc5_bp", "t5",
       "days_pos5", "imp1_bp", "exc1_bp", "t1", "present", "months", "active_days", "automated", "cloid_share",
       "builder_share", "hours_day", "fills_day", "twap_share", "liq_share"]
G[COL].to_parquet(WORK / "ranking.parquet", index=False)

show()
print(f"\n{ND} days, {len(G):,} pairs (wallet, coin), {G.user.nunique():,} wallets, {G.coin.nunique()} coins")
print("pairs by market type:", G.type.value_counts().to_dict())
m = pd.Series(True, index=G.index)
print("\nFunnel (display only, nothing is dropped):")
for lab, cond in (("all", m), ("volume >= 1M", G.vol >= 1e6), ("+ share >= 1 %", G.share >= .01), ("+ excess > 0", G.exc5 > 0),
                  ("+ t5 >= 3", G.t5 >= 3), ("+ present >= 30 %", G.present >= .3), ("+ automated", G.automated)):
    m = m & cond; print(f"  {lab:20s} {int(m.sum()):>9,}")
cols = ["coin", "type", "vol", "share", "taker_share", "exc5", "exc5_bp", "t5", "days_pos5", "present", "months", "automated",
        "cloid_share", "hours_day"]
T = G[cols].assign(vol=G.vol / 1e6, exc5=G.exc5 / 1e3, share=100 * G.share, taker_share=100 * G.taker_share,
                   present=100 * G.present, cloid_share=100 * G.cloid_share, days_pos5=100 * G.days_pos5)
print("\nA. Largest excess in dollars (vol in M$, exc5 in k$, shares in %):")
print(T.head(15).to_string())
print("\nB. Regular impact: t5 >= 3 on >= 10 active days, largest excess in dollars:")
print(T[(G.t5 >= 3) & (G.active_days >= 10)].head(15).to_string())

# classes
P = G[(G.vol >= 1e6) & (G.share >= .01)].copy()
P["cls"] = np.select([P.automated & (P.taker_share < .3), P.automated & (P.taker_share < .7), P.automated, P.present >= .3],
                     ["R1", "R2", "R3", "M1"], "M2")
P.to_parquet(WORK / "classes.parquet", index=False)
C = P.groupby("cls").agg(pairs=("user", "size"), wallets=("user", "nunique"), vol_bn=("vol", lambda x: x.sum() / 1e9),
                         share_med=("share", lambda x: x.median() * 100), present_med=("present", lambda x: x.median() * 100),
                         exc_bp_med=("exc5_bp", "median"), exc_bp_p90=("exc5_bp", lambda x: x.quantile(.9)),
                         t3=("t5", lambda x: int((x >= 3).sum())))
C["t3_and_3bp"] = [int(((P.cls == c) & (P.t5 >= 3) & (P.exc5_bp >= 3)).sum()) for c in C.index]
C["twap_50"] = [int(((P.cls == c) & (P.twap_share >= .5)).sum()) for c in C.index]
print(f"\nClasses among the {len(P):,} pairs that weigh on their market:")
print(C.round(1).to_string())
