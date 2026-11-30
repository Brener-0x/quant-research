"""Section 9. On markets without an external reference, do the wallets with an impact follow another listing of the
same asset?

Wallets: the first 30 of work/no_reference_wallets.parquet whose median take is at least 100 dollars. Their most active
coins (up to 4); candidate references for each coin: the other Hyperliquid markets of the same asset (other HIP-3
deployers of a stock or commodity, the perp for a spot token) and the Binance USDT perp of the same name when it exists
that day. Same measure as s07 and s08, 5 analysis days: anomalous gap reference - market at t0 - 0.2 s in its direction
(> 0 = it takes a lag), own impact at 5 min (how far its market stays beyond the reference). For each take, the
reference kept is the one with the largest gap (the most "ahead"): an upper bound of the explanation by another
listing.

    python s09b_other_listing.py
"""
from multiprocessing import Pool
import numpy as np, pandas as pd
from common import WORK, DATA, work, check_days, fills, price_at, reference_trades, show

DAYS = check_days(["20251015", "20251115", "20260215", "20260415", "20260515"])
ALIAS = {"UFART": "FARTCOIN", "KHYPE": "HYPE", "HPENGU": "PENGU"}
OUT = work("leadlag")
rng = np.random.default_rng(24)
U = pd.read_csv(DATA / "coin_reference.csv", keep_default_na=False)
SPOT = dict(zip(U.coin[U.coin.str.startswith("@")], U.base[U.coin.str.startswith("@")]))


def base_of(c):
    if c.startswith("@"):
        return SPOT.get(c, c)
    if "/" in c:
        return c.split("/")[0]
    return c.split(":")[-1]


def hl_day(args):
    d, bases = args
    L = [(e["coin"], e["time"], float(e["px"])) for _, e in fills(d) if e["crossed"] and base_of(e["coin"]) in bases]
    D = pd.DataFrame(L, columns=["coin", "t", "px"]).sort_values(["coin", "t"], kind="stable")
    D.to_parquet(OUT / f"hl_listing_{d}.parquet", index=False)
    return d


if __name__ == "__main__":
    W = pd.read_parquet(WORK / "no_reference_wallets.parquet")
    W = W[W.size_med >= 100].head(30)
    E = pd.read_parquet(WORK / "no_reference_events.parquet")
    E = E[E.user.isin(W.index) & E.day.isin(DAYS)]
    targets = E.groupby(["user", "coin"]).size().reset_index(name="n").sort_values("n", ascending=False).groupby("user").head(4)
    E = E.merge(targets[["user", "coin"]], on=["user", "coin"])
    bases = {base_of(c) for c in E.coin.unique()}
    print(f"{len(W)} wallets, {E.coin.nunique()} coins, {len(E):,} takes over 5 days; assets: {len(bases)}", flush=True)
    todo = [(d, bases) for d in DAYS if not (OUT / f"hl_listing_{d}.parquet").exists()]
    with Pool(4) as pool:
        for d in pool.imap_unordered(hl_day, todo):
            print(f"Hyperliquid {d} read", flush=True)
    L = []
    for d in DAYS:
        HLd = pd.read_parquet(OUT / f"hl_listing_{d}.parquet"); HLd["base"] = HLd.coin.map(base_of)
        d0 = int(pd.Timestamp(d).value // 1_000_000); grid = d0 + 1000 * np.arange(1, 86_400)
        Ed = E[E.day == d]
        for c in Ed.coin.unique():
            S = HLd[HLd.coin == c][["t", "px"]]
            if len(S) < 50:
                continue
            b = base_of(c)
            refs = {f"hl:{o}": HLd[HLd.coin == o][["t", "px"]] for o in HLd[HLd.base == b].coin.unique() if o != c}
            sym = f"{ALIAS.get(b, b).upper()}USDT"
            B = reference_trades("binance", sym, d)
            if len(B):
                refs[f"binance:{sym}"] = B
            e = Ed[Ed.coin == c]; T, sg = e.t0.to_numpy(), e.side.to_numpy()
            ta = d0 + rng.integers(60_000, 86_400_000 - 300_000, size=max(len(e), 20)); sa = rng.choice([-1, 1], size=len(ta))
            for name, R in refs.items():
                if len(R) < 50:
                    continue
                med = np.nanmedian(np.log(price_at(R, grid) / price_at(S, grid))) * 1e4
                gap = lambda t: np.log(price_at(R, t) / price_at(S, t)) * 1e4 - med
                for who, TT, ss, src in (("wallet", T, sg, e), ("random", ta, sa, None)):
                    D = pd.DataFrame({"who": who, "day": d, "coin": c, "ref": name, "t0": TT, "side": ss,
                                      "user": src.user.to_numpy() if src is not None else "",
                                      "session": src.session.to_numpy() if src is not None else ""})
                    D["gap"] = ss * gap(TT - 200); D["own_300"] = -ss * gap(TT + 300_000)
                    D["imp5"] = ss * (price_at(S, TT + 300_000) / price_at(S, TT - 200) - 1) * 1e4
                    L.append(D)
        print(d, "measured", flush=True)
    X = pd.concat(L, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    for k in ("gap", "own_300", "imp5"):
        X[k] = X[k].clip(-500, 500)
    show()
    M = X[X.who == "wallet"].dropna(subset=["gap"])
    best = M.loc[M.groupby(["day", "coin", "t0", "user"]).gap.idxmax()]            # most "ahead" reference, per take
    g = best.groupby("user")
    Rw = pd.DataFrame({"takes": g.size(), "gap": g.gap.mean(), "ahead_%": 100 * g.gap.apply(lambda s: (s > 3).mean()),
                       "imp5": g.imp5.mean(), "own_300": g.own_300.mean()})
    Rw["t_own"] = g.own_300.apply(lambda s: s.mean() / s.std() * np.sqrt(len(s)) if len(s) > 2 else np.nan)
    Rw = Rw.reindex(W.index).dropna(subset=["takes"]).reset_index(drop=True)
    Rw.index = Rw.index + 1
    print("\nBy wallet, in the order of the cumulative impact (most ahead reference at each take):\n", Rw.to_string())
    print(f"\nwallets that take when their market lags another listing (mean gap > 3 bp): {(Rw.gap > 3).sum()} of {len(Rw)}")
    print("\nBy session (stocks):\n", best[best.session != ""].groupby("session")[["gap", "imp5", "own_300"]].mean().to_string())
