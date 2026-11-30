"""Section 9. Markets without an external reference: the universe, then the impact of R2 and R3 takes on it.

1. Universe (--build, otherwise the frozen data/coin_reference.csv): every coin with R2/R3 taker events (work/top_pairs).
   For each, does a Binance or Bybit USDT perp exist (public daily file present, HEAD request, no download) at the start
   (2025-10-15) and at the end (2026-05-15) of the period? Names tried: COIN, 1000COIN, COIN for a "kCOIN", the base
   token for a spot "@N" (spotMeta), and the underlying asset for bridged tokens (UETH = ETH, UFART = FARTCOIN,
   HPENGU = PENGU) and staked HYPE (KHYPE). A spot token whose perp exists on Hyperliquid has that perp as internal
   reference; a stock, index or commodity listed by several HIP-3 deployers has an internal reference.
   Families: native spot, HIP-3 stocks and indices, HIP-3 commodities and FX, HIP-3 crypto, crypto perp.
2. Taker events (work/pass2/bursts: taker share >= 50 %, at least 0.5 minute of volume) of R2/R3 pairs on coins with
   no external reference over the whole period (none, internal, or partial). Unbiased move in its direction at 5 min
   (p_post_300s / p_pre) and 30 min (p_post_1800s / p_pre), bp, capped. Session: stocks and indices = New York stock
   market open (Mon-Fri 13:30-20:00 UTC in summer time, 14:30-21:00 in winter time; holidays not removed) or closed;
   commodities and FX = weekday or weekend.

    python s09a_no_reference.py [--build]
Output: work/no_reference_events.parquet, work/no_reference_wallets.parquet
"""
import argparse, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from common import WORK, DATA, bp, bot_pairs, pass2_days, info, show

STAMP = ["2025-10-15", "2026-05-15"]
COMMOD = {"GOLD", "SILVER", "NATGAS", "OIL", "WTI", "BRENT", "COPPER", "PLATINUM", "PALLADIUM", "URANIUM", "CORN", "WHEAT",
          "EUR", "JPY", "GBP", "CHF", "AUD", "CAD", "DXY", "GAS", "CL", "USOIL", "UKOIL"}
CRYPTO_HIP3 = {"BTC", "ETH", "SOL", "XRP", "HYPE", "DOGE", "ADA", "LINK", "PUMP", "FARTCOIN", "SUI", "LTC", "BNB", "AVAX", "ENA", "TRUMP"}
ALIAS = {"UFART": "FARTCOIN", "KHYPE": "HYPE", "HPENGU": "PENGU"}


def exists(url):
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30); return True
    except urllib.error.HTTPError:
        return False
    except Exception:
        return None


def candidates(base):
    base = ALIAS.get(base, base); b = base.upper()
    if base.startswith("k") and base[1:].isupper():
        return [f"1000{base[1:]}USDT", f"{base[1:]}USDT", f"1000000{base[1:]}USDT"]
    out = [f"{b}USDT", f"1000{b}USDT"]
    for x in ({b.lstrip("U")} if b.startswith("U") else set()) | ({b[1:]} if b.startswith("H") else set()):
        if len(x) >= 2:
            out += [f"{x}USDT", f"1000{x}USDT"]
    return out


def reference(base):
    """(binance, bybit): symbol found at the start AND the end, 'partial:' if only one of the two days, '' otherwise"""
    out = []
    for venue in ("binance", "bybit"):
        found = ""
        for s in candidates(base):
            ok = [bool(exists(f"https://data.binance.vision/data/futures/um/daily/aggTrades/{s}/{s}-aggTrades-{d}.zip" if venue == "binance"
                              else f"https://public.bybit.com/trading/{s}/{s}{d}.csv.gz")) for d in STAMP]
            if all(ok):
                found = s; break
            if any(ok) and not found:
                found = f"partial:{s}"
        out.append(found)
    return tuple(out)


def build():
    P = pd.read_parquet(WORK / "top_pairs.parquet")
    Cn = P.groupby("coin").agg(pairs=("user", "size"), events=("events", "sum"), imp_cum=("imp_cum", "sum")).reset_index()
    sm = info({"type": "spotMeta"}); tok = {t["index"]: t["name"] for t in sm["tokens"]}
    spot = {u["name"]: tok[u["tokens"][0]] for u in sm["universe"]}
    perps = {u["name"] for u in info({"type": "meta"})["universe"]}
    Cn["base"] = Cn.coin.map(lambda c: spot.get(c, c) if c.startswith("@") else (c.split("/")[0] if "/" in c else c.split(":")[-1]))
    Cn["dex"] = Cn.coin.map(lambda c: c.split(":")[0] if ":" in c else "")

    def family(r):
        if r.coin.startswith("@") or "/" in r.coin:
            return "native spot"
        if r.dex:
            b = r.base.upper()
            if b in CRYPTO_HIP3:
                return "HIP-3 crypto"
            if b in COMMOD or any(m in b for m in ("GOLD", "SILVER", "OIL", "GAS")):
                return "HIP-3 commodities, FX"
            return "HIP-3 stocks, indices"
        return "crypto perp"
    Cn["family"] = Cn.apply(family, axis=1)
    bases = sorted(set(Cn.base))
    with ThreadPoolExecutor(16) as ex:
        refs = dict(zip(bases, ex.map(reference, bases)))
    Cn["binance"] = Cn.base.map(lambda b: refs[b][0]); Cn["bybit"] = Cn.base.map(lambda b: refs[b][1])
    Cn["perp_hl"] = Cn.apply(lambda r: ALIAS.get(r.base, r.base) if r.family == "native spot" and ALIAS.get(r.base, r.base) in perps else "", axis=1)
    n_dex = Cn[Cn.dex != ""].groupby("base").dex.nunique()
    Cn["other_deployers"] = Cn.apply(lambda r: int(n_dex.get(r.base, 1)) - 1 if r.dex else 0, axis=1)
    ext = ((Cn.binance != "") & ~Cn.binance.str.startswith("partial")) | ((Cn.bybit != "") & ~Cn.bybit.str.startswith("partial"))

    def ref(r, e):
        if e:
            return "external"
        if str(r.binance).startswith("partial") or str(r.bybit).startswith("partial"):
            return "partial"
        if r.perp_hl:
            return "HL perp"
        if r.other_deployers > 0:
            return "other deployer"
        return "none"
    Cn["reference"] = [ref(r, e) for (_, r), e in zip(Cn.iterrows(), ext)]
    Cn[["coin", "base", "family", "binance", "bybit", "perp_hl", "other_deployers", "reference"]].to_csv(DATA / "coin_reference.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--build", action="store_true"); a = ap.parse_args()
    if a.build:
        build()
    U = pd.read_csv(DATA / "coin_reference.csv", keep_default_na=False)
    P = pd.read_parquet(WORK / "top_pairs.parquet")
    Cn = P.groupby("coin").agg(events=("events", "sum"), imp_cum=("imp_cum", "sum")).reset_index().merge(U, on="coin")
    tot = Cn.imp_cum.clip(lower=0).sum()
    show()
    print(f"{len(Cn)} coins with R2/R3 taker events over the 150 days")
    T = Cn.groupby(["family", "reference"]).agg(coins=("coin", "size"), events=("events", "sum"), imp=("imp_cum", lambda s: s.clip(lower=0).sum()))
    T["impact_share_%"] = 100 * T.imp / tot
    print(T.to_string())
    S = Cn[Cn.reference != "external"]
    print(f"\nno external reference over the whole period: {len(S)} coins, {100 * S.imp_cum.clip(lower=0).sum() / tot:.1f} % of the cumulative impact")

    U = U[U.reference != "external"][["coin", "family", "reference", "base"]]
    V = bot_pairs(("R2", "R3"))[["user", "coin", "cls"]].merge(U, on="coin")
    L = []
    for d in pass2_days():
        R = pd.read_parquet(WORK / "pass2" / "bursts" / f"{d}.parquet",
                            columns=["user", "coin", "side", "t0", "t1", "taker", "size", "n_orders", "notional", "p_pre", "p_post_300s", "p_post_1800s"])
        R = R[(R.taker >= .5) & (R["size"] >= .5)].merge(V, on=["user", "coin"])
        R["imp5"] = R.side * bp(R.p_post_300s, R.p_pre); R["imp30"] = R.side * bp(R.p_post_1800s, R.p_pre)
        L.append(R.drop(columns=["p_pre", "p_post_300s", "p_post_1800s", "taker"]).assign(day=d))
    E = pd.concat(L, ignore_index=True)
    ts = pd.to_datetime(E.t0, unit="ms"); day = ts.dt.normalize(); mn = ts.dt.hour * 60 + ts.dt.minute
    summer = (day < "2025-11-03") | (day >= "2026-03-09")
    opening = np.where(summer, 13 * 60 + 30, 14 * 60 + 30); weekday = ts.dt.dayofweek < 5
    market_open = weekday & (mn >= opening) & (mn < opening + 390)
    E["session"] = np.select([E.family == "HIP-3 stocks, indices", E.family == "HIP-3 commodities, FX"],
                             [np.where(market_open, "market open", "market closed"), np.where(weekday, "weekday", "weekend")], "")
    E.to_parquet(WORK / "no_reference_events.parquet", index=False)

    def t_days(df, v):
        dd = df.groupby("day")[v].mean()
        return dd.mean() / dd.std() * np.sqrt(len(dd)) if len(dd) > 2 else np.nan
    print(f"\n{len(E):,} takes, {E.user.nunique()} wallets, {E.coin.nunique()} coins, {E.day.nunique()} days")
    F = E.groupby(["family", "reference", "session"]).apply(lambda d: pd.Series({
        "takes": len(d), "wallets": d.user.nunique(), "coins": d.coin.nunique(), "imp5": d.imp5.mean(), "t5": t_days(d, "imp5"),
        "imp30": d.imp30.mean(), "t30": t_days(d, "imp30"), "pos5_%": 100 * (d.imp5 > 0).mean(), "size_med": d.notional.median()}))
    print("\nBy family, reference and session:\n", F.to_string())
    g = E.groupby("user")
    W = pd.DataFrame({"takes": g.size(), "coins": g.coin.nunique(), "days": g.day.nunique(), "imp5": g.imp5.mean(), "imp30": g.imp30.mean(),
                      "imp_cum": g.imp5.sum(), "size_med": g.notional.median(), "notional_M": g.notional.sum() / 1e6})
    tw = W.imp_cum.clip(lower=0).sum(); W["share_%"] = 100 * W.imp_cum / tw
    W = W.sort_values("imp_cum", ascending=False); W.to_parquet(WORK / "no_reference_wallets.parquet")
    print(f"\n{len(W)} wallets; top 10 / 20: {W['share_%'].head(10).sum():.1f} % / {W['share_%'].head(20).sum():.1f} % of the cumulative impact")
