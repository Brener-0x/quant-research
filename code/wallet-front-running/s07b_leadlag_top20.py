"""Section 7. The test of s07a on all 20 wallets of s06b (Figures 8 and 9).

Per wallet: its 4 most active coins (taker events) that have a Binance USDT perp (Hyperliquid perp: COIN, or 1000COIN
for kCOIN; HIP-3 "dex:COIN": COIN; spot "@N": its base token from spotMeta). Same 5 days and same measures as s07a:
anomalous gap Binance - Hyperliquid in its direction at t0 - 0.2 s (the coin's median gap that day removed), the path of
Hyperliquid and Binance afterwards, and random instants on the same coins and days. Binance only (Bybit gave the same
answer in s07a). "Ahead" = gap > 3 bp (it takes a lag of Hyperliquid), "against" = gap <= 0.
95 % confidence interval of each wallet's mean gap: standard error clustered by (coin, day), since takes on one coin on
one day are not independent.

    python s07b_leadlag_top20.py
Output: work/leadlag/top20_events.parquet
"""
from multiprocessing import Pool
import numpy as np, pandas as pd
from common import WORK, work, check_days, taker_trades, price_at, reference_trades, spot_names, binance_symbol, show

DAYS = check_days(["20251015", "20251115", "20260215", "20260415", "20260515"])
N_COINS = 4
OUT = work("leadlag")
rng = np.random.default_rng(22)


def hl_day(args):
    d, coins = args
    taker_trades(d, lambda c: c in coins).to_parquet(OUT / f"hl_top20_{d}.parquet", index=False)
    return d


def mean_ci(g, col="gap"):
    """mean and 95 % half-width, standard error clustered by (coin, day)"""
    x = g[col].to_numpy(); n = len(x); m = x.mean()
    s = (g.assign(r=x - m).groupby(["coin", "day"]).r.sum() ** 2).sum()
    return m, 1.96 * np.sqrt(s) / n


if __name__ == "__main__":
    W = pd.read_parquet(WORK / "top_wallets.parquet").head(20).reset_index(drop=True)
    P = pd.read_parquet(WORK / "top_pairs.parquet")
    Ent = pd.read_parquet(WORK / "entities.parquet")[["user", "entity"]]
    spot = spot_names()
    choice = {}
    for i, w in W.iterrows():
        cs = []
        for _, p in P[P.user == w.user].sort_values("events", ascending=False).iterrows():
            sym = binance_symbol(p.coin, spot)
            if len(reference_trades("binance", sym, DAYS[0])) or len(reference_trades("binance", sym, DAYS[-1])):
                cs.append((p.coin, sym))
            if len(cs) == N_COINS:
                break
        choice[w.user] = cs
        print(f"rank {i + 1:2d}: {[c for c, _ in cs]}", flush=True)
    union = sorted({c for cs in choice.values() for c, _ in cs})
    todo = [(d, set(union)) for d in DAYS if not (OUT / f"hl_top20_{d}.parquet").exists()]
    with Pool(4) as pool:
        for d in pool.imap_unordered(hl_day, todo):
            print(f"Hyperliquid {d} read", flush=True)
    L = []
    for d in DAYS:
        HLd = pd.read_parquet(OUT / f"hl_top20_{d}.parquet")
        R = pd.read_parquet(WORK / "pass2" / "bursts" / f"{d}.parquet", columns=["user", "coin", "side", "t0", "taker", "size", "n_orders"])
        R = R[(R.taker >= .5) & (R["size"] >= .5)]
        d0 = int(pd.Timestamp(d).value // 1_000_000); grid = d0 + 1000 * np.arange(1, 86_400)
        med = {}
        for i, w in W.iterrows():
            for c, sym in choice[w.user]:
                S, B = HLd[HLd.coin == c], reference_trades("binance", sym, d)
                if len(S) == 0 or len(B) == 0:
                    continue
                if c not in med:
                    med[c] = np.nanmedian(np.log(price_at(B, grid) / price_at(S, grid))) * 1e4
                e = R[(R.user == w.user) & (R.coin == c)]
                ta = d0 + rng.integers(60_000, 86_400_000 - 300_000, size=max(2 * len(e), 20))
                for who, T, sg, n in (("wallet", e.t0.to_numpy(), e.side.to_numpy(), e.n_orders.to_numpy()),
                                      ("random", ta, rng.choice([-1, 1], size=len(ta)), np.zeros(len(ta), int))):
                    if len(T) == 0:
                        continue
                    D = pd.DataFrame({"rank": i + 1, "user": w.user, "who": who, "coin": c, "day": d, "t0": T, "side": sg, "n_orders": n})
                    hp = price_at(S, T - 200)
                    D["gap"] = sg * (np.log(price_at(B, T - 200) / hp) * 1e4 - med[c])
                    D["bin_before"] = sg * (price_at(B, T - 200) / price_at(B, T - 30_000) - 1) * 1e4
                    for o in (5, 30, 300):
                        D[f"hl_{o}"] = sg * (price_at(S, T + o * 1000) / hp - 1) * 1e4
                        D[f"bin_{o}"] = sg * (price_at(B, T + o * 1000) / price_at(B, T - 200) - 1) * 1e4
                    L.append(D)
        print(d, "measured", flush=True)
    X = pd.concat(L, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    num = ["gap", "bin_before", "hl_5", "hl_30", "hl_300", "bin_5", "bin_30", "bin_300"]; X[num] = X[num].clip(-500, 500)
    X = X.merge(Ent, on="user", how="left"); X.to_parquet(OUT / "top20_events.parquet", index=False)

    show()
    E, Hz = X[X.who == "wallet"], X[X.who == "random"]
    g = E.groupby("rank")
    T = pd.DataFrame({"entity": g.entity.first(), "coins": g.coin.unique().map(lambda s: ", ".join(s)), "takes": g.size(),
                      "gap_mean": g.gap.mean(), "gap_med": g.gap.median(), "pos_%": 100 * g.gap.apply(lambda s: (s > 0).mean()),
                      "ahead_%": 100 * g.gap.apply(lambda s: (s > 3).mean()), "against_%": 100 * g.gap.apply(lambda s: (s <= 0).mean()),
                      "hl_30": g.hl_30.mean(), "hl_300": g.hl_300.mean(), "bin_300": g.bin_300.mean()})
    T["random_gap"] = Hz.groupby("rank").gap.mean()
    T["hl_300_ahead"] = E[E.gap > 3].groupby("rank").hl_300.mean()
    T["hl_300_against"] = E[E.gap <= 0].groupby("rank").hl_300.mean()
    print("\nBy wallet (bp in its direction; gap at t0 - 0.2 s; hl_x = Hyperliquid from t0 - 0.2 s to t0 + x s):")
    print(T.to_string())
    Ev, Hv = E.dropna(subset=["gap"]), Hz.dropna(subset=["gap"])
    K = []
    for r, gg in Ev.groupby("rank"):
        m, ic = mean_ci(gg); mh, ich = mean_ci(Hv[Hv["rank"] == r])
        K.append({"rank": r, "entity": gg.entity.iloc[0], "takes": len(gg), "cells": gg.groupby(["coin", "day"]).ngroups,
                  "gap": m, "ci": ic, "random": mh, "ci_random": ich})
    K = pd.DataFrame(K)
    print("\nFigure 8: mean gap with 95 % CI clustered by (coin, day):\n", K.to_string(index=False))
    m, ic = mean_ci(Ev); mh, ich = mean_ci(Hv)
    print(f"all 20: {m:.2f} +- {ic:.2f} bp ({len(Ev)} takes); random {mh:.2f} +- {ich:.2f} ({len(Hv)})")
    print(f"intervals entirely above zero: {(K.gap - K.ci > 0).sum()} of 20")
    print(f"after a take against Binance, Hyperliquid moves against the wallet in {(T.hl_300_against < 0).sum()} of 20 wallets")
