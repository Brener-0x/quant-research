"""Shared paths, calendar and helpers.

Environment variables:
  HL_FILLS     folder of Hyperliquid node fills, one sub-folder per day (YYYYMMDD) holding the hourly
               node_fills_by_block files (*.lz4) as published in the hl-mainnet-node-data bucket.
  WALLET_WORK  folder for every derived table (default: ./work next to this file).
"""
import gzip, io, json, os, time, urllib.error, urllib.request, zipfile
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RAW = Path(os.environ.get("HL_FILLS", HERE / "raw"))
WORK = Path(os.environ.get("WALLET_WORK", HERE / "work"))

ANALYSIS = ["202510", "202511", "202602", "202604", "202605"]     # 150 days
SEALED = ["202606", "202607", "202608", "202609", "202610"]       # kept for a frozen rule, never read here
GAP = 60_000            # ms between two orders of one burst
CAP = 500               # bp, cap against aberrant prints
INFO = "https://api.hyperliquid.xyz/info"


def work(*parts):
    p = WORK.joinpath(*parts); p.mkdir(parents=True, exist_ok=True); return p


def analysis_days():
    if RAW.exists():
        d = sorted(p.name for p in RAW.iterdir() if p.is_dir() and p.name[:6] in ANALYSIS)
        if d:
            return d
    return sorted(f.stem for f in (WORK / "daily_pairs").glob("*.parquet") if f.stem[:6] in ANALYSIS)


def check_days(days):
    assert all(d[:6] in ANALYSIS for d in days), "sealed months are not read"
    return days


def hourly_files(day):
    return sorted((RAW / day).glob("*.lz4"), key=lambda p: int(p.stem))


def fills(day):
    """Every fill of one day, as (wallet, event) pairs, in file order."""
    import lz4.frame
    for f in hourly_files(day):
        with lz4.frame.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                for u, e in json.loads(line)["events"]:
                    yield u, e


def taker_trades(day, keep):
    """Taker side of every trade (one per trade) for the coins for which keep(coin) is true: coin, t, px."""
    L = [(e["coin"], e["time"], float(e["px"])) for _, e in fills(day) if e["crossed"] and keep(e["coin"])]
    return pd.DataFrame(L, columns=["coin", "t", "px"]).sort_values(["coin", "t"], kind="stable").reset_index(drop=True)


def coin_type(c):
    return "HIP-3" if ":" in c else ("spot" if c.startswith("@") or "/" in c else ("other" if c.startswith("#") else "perp"))


def day_start_ms(d):
    return int(pd.Timestamp(d).value // 1_000_000)


def bp(a, b):
    """(a / b - 1) in bp, capped."""
    return np.clip((a / b - 1) * 1e4, -CAP, CAP)


def t_day(df, col, day="day"):
    """t statistic of column col, with the day as the unit of inference."""
    m = df.groupby(day)[col].mean().dropna()
    return m.mean() / m.std() * np.sqrt(len(m)) if len(m) > 2 else np.nan


def price_at(D, t):
    """Last trade at or before t (D sorted by t with columns t, px)."""
    tt, pp = D.t.to_numpy(), D.px.to_numpy()
    i = np.searchsorted(tt, t, side="right") - 1
    return np.where(i >= 0, pp[np.clip(i, 0, None)], np.nan)


def bot_pairs(classes=("R1", "R2", "R3")):
    V = pd.read_parquet(WORK / "classes.parquet", columns=["user", "coin", "cls", "type"])
    return V[V.cls.isin(classes)]


def info(payload, pause=0.3):
    r = urllib.request.Request(INFO, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    time.sleep(pause)
    return json.loads(urllib.request.urlopen(r, timeout=30).read())


def spot_names():
    """Spot pair '@N' -> base token name, from the public spotMeta endpoint."""
    sm = info({"type": "spotMeta"})
    tok = {t["index"]: t["name"] for t in sm["tokens"]}
    return {u["name"]: tok[u["tokens"][0]] for u in sm["universe"]}


def binance_symbol(coin, spot):
    """Binance USDT perp symbol for a Hyperliquid coin (kSHIB -> 1000SHIBUSDT; '@N' -> its base token)."""
    base = spot.get(coin, coin.split("/")[0]) if (coin.startswith("@") or "/" in coin) else coin.split(":")[-1]
    if base.startswith("k") and base[1:].isupper():
        return f"1000{base[1:]}USDT"
    return f"{base.upper()}USDT"


def reference_trades(venue, sym, day):
    """Public daily trades of a USDT perp (Binance aggTrades or Bybit trading files), cached: t (ms), px."""
    d = f"{day[:4]}-{day[4:6]}-{day[6:]}"
    f = work("reference") / f"{venue}_{sym}_{day}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    try:
        if venue == "binance":
            raw = urllib.request.urlopen(
                f"https://data.binance.vision/data/futures/um/daily/aggTrades/{sym}/{sym}-aggTrades-{d}.zip", timeout=180).read()
            z = zipfile.ZipFile(io.BytesIO(raw)); D = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None, low_memory=False)
            if not str(D.iloc[0, 0]).isdigit():
                D = D.iloc[1:]
            D = pd.DataFrame({"t": D[5].astype(np.int64), "px": D[1].astype(float)})
        else:
            raw = urllib.request.urlopen(f"https://public.bybit.com/trading/{sym}/{sym}{d}.csv.gz", timeout=180).read()
            D = pd.read_csv(io.BytesIO(gzip.decompress(raw)))
            D = pd.DataFrame({"t": (D.timestamp.astype(float) * 1000).round().astype(np.int64), "px": D.price.astype(float)})
    except urllib.error.HTTPError:
        D = pd.DataFrame({"t": np.array([], np.int64), "px": np.array([], float)})
    D = D.sort_values("t", kind="stable").reset_index(drop=True)
    D.to_parquet(f, index=False)
    return D


def show():
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    pd.options.display.float_format = "{:.2f}".format


def group_sums(df, keys, vals):
    """Per-group sums of one day: count, sum, count > 0 and count of non-missing values of each column."""
    t = df[keys].copy()
    for v in vals:
        x = df[v].to_numpy(dtype=float); ok = ~np.isnan(x)
        t["s_" + v] = np.where(ok, x, 0); t["p_" + v] = (x > 0).astype(float); t["c_" + v] = ok.astype(float)
    g = t.groupby(keys, observed=True).sum(); g["n"] = t.groupby(keys, observed=True).size()
    return g


def group_final(L, keys, vals):
    """Overall mean, % > 0 and day-by-day t statistic (at least 10 days) from a list of daily group_sums."""
    S = pd.concat(L); tot = S.groupby(keys, observed=True).sum(); out = pd.DataFrame({"n": tot.n})
    for v in vals:
        out[v] = tot["s_" + v] / tot["c_" + v]; out["pos_" + v] = 100 * tot["p_" + v] / tot["c_" + v]
        d = (S["s_" + v] / S["c_" + v].where(S["c_" + v] > 0)).groupby(keys, observed=True)
        m, s, nd = d.mean(), d.std(), d.count()
        out["t_" + v] = (m / s * np.sqrt(nd)).where(nd >= 10)
    out["days"] = S.groupby(keys, observed=True).size()
    return out


def pass2_days():
    return check_days(sorted(f.stem for f in (WORK / "pass2" / "large").glob("*.parquet")))
