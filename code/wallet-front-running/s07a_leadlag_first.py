"""Section 7. Does the first wallet react to a faster price (Binance, Bybit) before its takes?

Pre-registered question: if it reacts to a faster market, the reference moves in its direction in the seconds before
its take while Hyperliquid stays still. For each of its taker events (work/pass2/bursts: taker share >= 50 %, at least
0.5 minute of volume) on 6 of its coins and 5 days (one per analysis month), in its direction and in bp:
- the path of the last trade around its first fill (t0) on Hyperliquid (taker side), Binance and Bybit (USDT perps,
  public trades), from t0 - 30 s to t0 + 300 s, relative to the price at t0 - 30 s;
- the anomalous gap between reference and Hyperliquid just before t0 (t0 - 0.2 s), minus the coin's median gap that
  day (second by second): > 0 = the reference has already moved in its direction and Hyperliquid not yet.
Control: random instants on the same coins and days, random side (expected: 0). Clocks: Hyperliquid = block time,
Binance and Bybit = exchange time; an offset of 0.1 to 0.3 s is possible.

    python s07a_leadlag_first.py --rank 1
"""
import argparse
import numpy as np, pandas as pd
from common import WORK, work, check_days, taker_trades, price_at, reference_trades, show

DAYS = check_days(["20251015", "20251115", "20260215", "20260415", "20260515"])
COINS = {"kSHIB": "1000SHIBUSDT", "POPCAT": "POPCATUSDT", "APT": "APTUSDT", "SNX": "SNXUSDT", "SPX": "SPXUSDT", "ZEC": "ZECUSDT"}
OFFS = [-30, -10, -5, -2, -1, -0.5, -0.2, 0, 0.5, 1, 2, 5, 10, 30, 60, 300]
VEN = ["hl", "binance", "bybit"]
ap = argparse.ArgumentParser(); ap.add_argument("--rank", type=int, default=1); a = ap.parse_args()
USER = pd.read_parquet(WORK / "top_wallets.parquet").iloc[a.rank - 1].user
rng = np.random.default_rng(19)
OUT = work("leadlag")


def hl_day(d):
    f = OUT / f"hl_first_{d}.parquet"
    if not f.exists():
        taker_trades(d, lambda c: c in COINS).to_parquet(f, index=False)
    return pd.read_parquet(f)


L = []
for d in DAYS:
    HLd = hl_day(d)
    R = pd.read_parquet(WORK / "pass2" / "bursts" / f"{d}.parquet", columns=["user", "coin", "side", "t0", "taker", "size", "n_orders"])
    R = R[(R.user == USER) & (R.taker >= .5) & (R["size"] >= .5) & R.coin.isin(COINS)]
    d0 = int(pd.Timestamp(d).value // 1_000_000)
    for c, sym in COINS.items():
        S = {"hl": HLd[HLd.coin == c][["t", "px"]].reset_index(drop=True), "binance": reference_trades("binance", sym, d),
             "bybit": reference_trades("bybit", sym, d)}
        if len(S["hl"]) == 0:
            continue
        grid = d0 + 1000 * np.arange(1, 86_400)
        med = {v: np.nanmedian(np.log(price_at(S[v], grid) / price_at(S["hl"], grid))) * 1e4 for v in ("binance", "bybit") if len(S[v])}
        e = R[R.coin == c]
        ta = d0 + rng.integers(60_000, 86_400_000 - 300_000, size=4 * max(len(e), 50))
        for who, T, sg, n in (("wallet", e.t0.to_numpy(), e.side.to_numpy(), e.n_orders.to_numpy()),
                              ("random", ta, rng.choice([-1, 1], size=len(ta)), np.zeros(len(ta), int))):
            if len(T) == 0:
                continue
            D = pd.DataFrame({"who": who, "coin": c, "day": d, "t0": T, "side": sg, "n_orders": n})
            for v in VEN:
                if len(S[v]) == 0:
                    continue
                p30 = price_at(S[v], T - 30_000)
                for o in OFFS:
                    D[f"{v}_{o}"] = sg * (price_at(S[v], T + int(o * 1000)) / p30 - 1) * 1e4
                if v != "hl":
                    for o in (-0.2, 5, 30, 300):
                        tt = T + int(o * 1000)
                        D[f"gap_{v}_{o}"] = sg * (np.log(price_at(S[v], tt) / price_at(S["hl"], tt)) * 1e4 - med[v])
            L.append(D)
    print(d, "done", flush=True)

X = pd.concat(L, ignore_index=True).replace([np.inf, -np.inf], np.nan)
cols = [c for c in X.columns if c.startswith(("hl_", "binance_", "bybit_", "gap_"))]
X[cols] = X[cols].clip(-500, 500)
show()
E, Hz = X[X.who == "wallet"], X[X.who == "random"]
print(f"\nwallet of rank {a.rank}: {len(E)} events, {len(Hz)} random instants;", E.groupby("coin").size().to_dict())
for v in VEN:
    print(f"\nPath of {v} (bp in its direction, from t0 - 30 s), mean:")
    print(X.groupby("who")[[f"{v}_{o}" for o in OFFS if f"{v}_{o}" in X]].mean().rename(columns=lambda s: s.split("_")[1]).to_string())
print("\nAnomalous gap reference - Hyperliquid, in its direction (bp): mean / median / % > 0")
for v in ("binance", "bybit"):
    for o in (-0.2, 5, 30, 300):
        k = f"gap_{v}_{o}"; s = E[k].dropna(); h = Hz[k].dropna()
        print(f"  {v:8s} t0{o:+} s: wallet {s.mean():6.2f} / {s.median():6.2f} / {100 * (s > 0).mean():5.1f} %"
              f"   random {h.mean():6.2f} / {100 * (h > 0).mean():5.1f} %  (n {len(s)})")
print("\nBy coin: Binance gap at t0 - 0.2 s (mean, % > 0) and Hyperliquid path to t0 + 300 s")
print(E.groupby("coin").agg(n=("t0", "size"), gap=("gap_binance_-0.2", "mean"), pos=("gap_binance_-0.2", lambda s: 100 * (s > 0).mean()),
                            hl_after=("hl_300", "mean"), hl_t0=("hl_0", "mean")).to_string())
E = E.assign(group=pd.cut(E["gap_binance_-0.2"], [-np.inf, 0, 3, np.inf], labels=["Binance not ahead (<= 0)", "slightly (0-3 bp)", "ahead (> 3 bp)"]))
G = E.groupby("group", observed=True)
T = G.agg(n=("t0", "size"), gap=("gap_binance_-0.2", "mean"), bin_before=("binance_-0.2", "mean"), hl_before=("hl_-0.2", "mean"))
for o in (0, 5, 30, 300):
    T[f"hl_{o}"] = G[f"hl_{o}"].mean() - G["hl_-0.2"].mean(); T[f"bin_{o}"] = G[f"binance_{o}"].mean() - G["binance_-0.2"].mean()
print("\nBy Binance's lead at t0 - 0.2 s: move from t0 - 0.2 s (bp in its direction)\n", T.to_string())
