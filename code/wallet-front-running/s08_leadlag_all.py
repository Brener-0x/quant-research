"""Section 8. Do all R2 and R3 taker wallets follow Binance, and coin by coin, which venue leads the price?

Prediction written before the computation: on a coin with a larger reference market, arbitrageurs keep Hyperliquid on
a leash, a wallet that pushes Hyperliquid alone is pulled back within seconds, and the only move that lasts is the
reference's. Hence an own impact close to zero for every wallet on those coins.
2 analysis days (20251115, 20260415). Events = taker events (work/pass2/bursts: taker share >= 50 %, at least 0.5 minute
of volume) of every R2 and R3 pair, on coins with a Binance USDT perp on both days. Per event, in its direction, bp, the
coin's median gap that day removed:
- gap = Binance - Hyperliquid at t0 - 0.2 s (> 0: Hyperliquid lags and the wallet takes that lag);
- own_30, own_300 = -gap at t0 + 30 s / + 300 s = how far Hyperliquid stays beyond Binance in its direction: its own
  impact (0 when Hyperliquid is back on Binance).
Per coin: correlation of one-second returns, Binance at t - 1 s with Hyperliquid at t against the reverse; a venue leads
when its correlation exceeds the other's by more than 0.02, otherwise there is no clear leader.

    python s08_leadlag_all.py
"""
from multiprocessing import Pool
import numpy as np, pandas as pd
from common import WORK, work, check_days, taker_trades, price_at, reference_trades, spot_names, binance_symbol, bot_pairs, show

DAYS = check_days(["20251115", "20260415"])
OUT = work("leadlag")


def hl_day(args):
    d, coins = args
    taker_trades(d, lambda c: c in coins).to_parquet(OUT / f"hl_all_{d}.parquet", index=False)
    return d


def corr(a, b):
    m = ~np.isnan(a) & ~np.isnan(b)
    return np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 100 and a[m].std() > 0 and b[m].std() > 0 else np.nan


if __name__ == "__main__":
    V = bot_pairs(("R2", "R3"))
    Ev = []
    for d in DAYS:
        R = pd.read_parquet(WORK / "pass2" / "bursts" / f"{d}.parquet", columns=["user", "coin", "side", "t0", "taker", "size", "n_orders", "notional"])
        Ev.append(R[(R.taker >= .5) & (R["size"] >= .5)].merge(V, on=["user", "coin"]).assign(day=d))
    Ev = pd.concat(Ev, ignore_index=True)
    spot = spot_names()
    coins = Ev.coin.value_counts()
    sym = {c: binance_symbol(c, spot) for c in coins.index}
    listed = {c: all(len(reference_trades("binance", sym[c], d)) > 0 for d in DAYS) for c in coins.index}
    with_b = sorted(c for c, ok in listed.items() if ok)
    print(f"{len(coins)} coins with R2/R3 takes; {len(with_b)} have a Binance perp on both days", flush=True)
    todo = [(d, set(with_b)) for d in DAYS if not (OUT / f"hl_all_{d}.parquet").exists()]
    with Pool(2) as pool:
        for d in pool.imap_unordered(hl_day, todo):
            print(f"Hyperliquid {d} read", flush=True)
    L, LC = [], []
    for d in DAYS:
        HLd = pd.read_parquet(OUT / f"hl_all_{d}.parquet")
        d0 = int(pd.Timestamp(d).value // 1_000_000); grid = d0 + 1000 * np.arange(1, 86_400)
        E = Ev[(Ev.day == d) & Ev.coin.isin(with_b)]
        for c in with_b:
            S, B = HLd[HLd.coin == c], reference_trades("binance", sym[c], d)
            if len(S) < 100 or len(B) < 100:
                continue
            ph, pb_ = price_at(S, grid), price_at(B, grid)
            med = np.nanmedian(np.log(pb_ / ph)) * 1e4
            rh, rb = np.diff(np.log(ph)), np.diff(np.log(pb_))
            LC.append({"coin": c, "day": d, "corr_0": corr(rh, rb), "binance_leads": corr(rh[1:], rb[:-1]), "hl_leads": corr(rb[1:], rh[:-1])})
            e = E[E.coin == c]
            if len(e) == 0:
                continue
            T, sg = e.t0.to_numpy(), e.side.to_numpy()
            gap = lambda t: np.log(price_at(B, t) / price_at(S, t)) * 1e4 - med
            D = e[["user", "coin", "cls", "type", "side", "t0", "n_orders", "notional", "day"]].copy()
            D["gap"] = sg * gap(T - 200)
            D["own_30"] = -sg * gap(T + 30_000); D["own_300"] = -sg * gap(T + 300_000)
            D["hl_300"] = sg * (price_at(S, T + 300_000) / price_at(S, T - 200) - 1) * 1e4
            L.append(D)
        print(d, "measured", flush=True)
    X = pd.concat(L, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    for k in ("gap", "own_30", "own_300", "hl_300"):
        X[k] = X[k].clip(-500, 500)
    X.to_parquet(OUT / "all_events.parquet", index=False)
    CC = pd.DataFrame(LC).groupby("coin").mean(numeric_only=True)
    CC["leader"] = np.where(CC.binance_leads > CC.hl_leads + .02, "Binance",
                            np.where(CC.hl_leads > CC.binance_leads + .02, "Hyperliquid", "no clear leader"))
    without = coins[[c for c in coins.index if not listed[c]]]
    CC.to_parquet(OUT / "leader_by_coin.parquet")

    show()
    print(f"\n{len(X):,} takes measured, {X.user.nunique()} wallets, {X.coin.nunique()} coins")
    print(f"takes on coins without a Binance perp: {int(without.sum()):,} ({100 * without.sum() / coins.sum():.1f} %), {len(without)} coins")
    print("\nWhich venue leads, coin by coin:", CC.leader.value_counts().to_dict())
    g = X.groupby("user")
    Wt = pd.DataFrame({"takes": g.size(), "coins": g.coin.nunique(), "notional_k": g.notional.sum() / 1e3, "gap": g.gap.mean(),
                       "own_30": g.own_30.mean(), "own_300": g.own_300.mean(), "hl_300": g.hl_300.mean()})
    Wt["t_own_300"] = g.own_300.apply(lambda s: s.mean() / s.std() * np.sqrt(len(s)) if len(s) > 2 else np.nan)
    top = set(pd.read_parquet(WORK / "top_wallets.parquet").head(20).user)
    Wt["top20"] = Wt.index.isin(top)
    W30 = Wt[Wt.takes >= 30].sort_values("takes", ascending=False).reset_index(drop=True)
    print(f"\nWallets with >= 30 takes: {len(W30)} (top 20 among them: {int(W30.top20.sum())})")
    print("their mean gap (bp), quantiles:", W30.gap.quantile([.1, .25, .5, .75, .9]).round(2).to_dict())
    print(f"share with a mean gap > 3 bp (arbitrage): {100 * (W30.gap > 3).mean():.1f} %; <= 1 bp: {100 * (W30.gap <= 1).mean():.1f} %")
    print("own impact at 5 min (bp), quantiles:", W30.own_300.quantile([.1, .25, .5, .75, .9]).round(2).to_dict())
    print(f"wallets with an own impact at 5 min > 3 bp and t > 3: {int(((W30.own_300 > 3) & (W30.t_own_300 > 3)).sum())}")
    print("\nNot arbitrageurs (mean gap <= 1 bp), by number of takes:\n", W30[W30.gap <= 1].head(10).to_string())
    print("\nLargest own impact at 5 min (t > 3):\n", W30[W30.t_own_300 > 3].sort_values("own_300", ascending=False).head(10).to_string())
    print("\nAll takes, by class:\n", X.groupby("cls")[["gap", "own_30", "own_300", "hl_300"]].mean().to_string())
