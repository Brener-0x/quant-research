"""Section 3. One pass over the fills: additive sums per (wallet, coin, day).

For every fill, the move of the price in the wallet's direction between its fill and the close of minute +1 and +5
(last trade of the minute, carried forward). Aggregated exactly per minute:
    impact $ = P(m + k) * S1 - S2,   S1 = sum(sign * size),  S2 = sum(sign * size * price)   (sign +1 buy, -1 sell),
kept separately for taker (crossed) and maker fills, so that each wallet can be compared with the average wallet of
the same coin and the same taker/maker mix (s03b).
Other sums: notional, taker notional, largest |position| (startPosition x price), TWAP notional, fills, fills with a
client order id, fills through a builder (third-party front-end), liquidation notional, active minutes and hours.

    python s03a_daily_pairs.py --day 20251015        one day
    python s03a_daily_pairs.py --all --workers 4     the 150 analysis days
Output: work/daily_pairs/<day>.parquet
"""
import argparse, json, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
import lz4.frame
from common import work, analysis_days, check_days, hourly_files

OUT = work("daily_pairs")
SUMS = dict(notional=("notional", "sum"), notional_taker=("notional_taker", "sum"), s1_t=("s1_t", "sum"), s2_t=("s2_t", "sum"),
            s1_m=("s1_m", "sum"), s2_m=("s2_m", "sum"), max_pos=("max_pos", "max"), notional_twap=("notional_twap", "sum"),
            fills=("fills", "sum"), fills_cloid=("fills_cloid", "sum"), fills_builder=("fills_builder", "sum"),
            notional_liq=("notional_liq", "sum"))


def read_hour(path):
    """fills of one hourly file -> aggregate per (wallet, coin, minute), and the last price of each (coin, minute)"""
    U, C, PX, SZ, SG, T, CR, POS, TW, CL, BU, LQ = ([] for _ in range(12))
    with lz4.frame.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            for u, e in json.loads(line)["events"]:
                U.append(u); C.append(e["coin"]); PX.append(float(e["px"])); SZ.append(float(e["sz"]))
                SG.append(1 if e["side"] == "B" else -1); T.append(e["time"]); CR.append(bool(e["crossed"]))
                POS.append(abs(float(e["startPosition"]))); TW.append(e.get("twapId") is not None)
                CL.append(e.get("cloid") is not None); BU.append(e.get("builder") is not None); LQ.append("liquidation" in e)
    if not U:
        return None, None
    px = np.array(PX); sz = np.array(SZ); sg = np.array(SG, dtype=np.int8); cr = np.array(CR)
    no = px * sz
    D = pd.DataFrame({"user": U, "coin": C, "m": np.array(T, dtype=np.int64) // 60000, "t": np.array(T, dtype=np.int64),
                      "px": px, "notional": no, "notional_taker": np.where(cr, no, 0.0),
                      "s1_t": np.where(cr, sg * sz, 0.0), "s2_t": np.where(cr, sg * sz * px, 0.0),
                      "s1_m": np.where(cr, 0.0, sg * sz), "s2_m": np.where(cr, 0.0, sg * sz * px),
                      "max_pos": np.array(POS) * px, "notional_twap": np.where(TW, no, 0.0), "fills": 1,
                      "fills_cloid": np.array(CL, dtype=np.int32), "fills_builder": np.array(BU, dtype=np.int32),
                      "notional_liq": np.where(LQ, no, 0.0)})
    last = D.sort_values("t").groupby(["coin", "m"], sort=False).px.last()
    A = D.groupby(["user", "coin", "m"], sort=False).agg(**SUMS).reset_index()
    return A, last


def one_day(day):
    t0 = time.time()
    parts, prices = [], []
    for f in hourly_files(day):
        a, p = read_hour(f)
        if a is not None:
            parts.append(a); prices.append(p)
    A = pd.concat(parts, ignore_index=True)
    A = A.groupby(["user", "coin", "m"], sort=False).agg(**SUMS).reset_index()       # minutes split across two files
    P = pd.concat(prices); P = P[~P.index.duplicated(keep="last")].sort_index()
    for k in (1, 5):                                                                    # close of minute m + k
        fut = np.full(len(A), np.nan)
        for coin, g in P.groupby(level=0, sort=False):
            mins = g.index.get_level_values(1).to_numpy(); vals = g.to_numpy()
            sel = A.coin.to_numpy() == coin
            if not sel.any():
                continue
            i = np.searchsorted(mins, A.m.to_numpy()[sel] + k, side="right") - 1
            fut[sel] = np.where(i >= 0, vals[np.clip(i, 0, None)], np.nan)
        A[f"imp{k}_taker"] = fut * A.s1_t - A.s2_t
        A[f"imp{k}_maker"] = fut * A.s1_m - A.s2_m
    A["h"] = (A.m // 60) % 24
    A["active_min"] = 1
    J = A.groupby(["user", "coin"], sort=False).agg(
        notional=("notional", "sum"), notional_taker=("notional_taker", "sum"), imp1_taker=("imp1_taker", "sum"),
        imp1_maker=("imp1_maker", "sum"), imp5_taker=("imp5_taker", "sum"), imp5_maker=("imp5_maker", "sum"),
        max_pos=("max_pos", "max"), notional_twap=("notional_twap", "sum"), fills=("fills", "sum"),
        fills_cloid=("fills_cloid", "sum"), fills_builder=("fills_builder", "sum"), notional_liq=("notional_liq", "sum"),
        minutes=("active_min", "sum"), hours=("h", "nunique")).reset_index()
    J["day"] = day
    J.to_parquet(OUT / f"{day}.parquet", index=False)
    return day, len(J), round(time.time() - t0, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--day"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    days = [a.day] if a.day else (analysis_days() if a.all else sys.exit("--day YYYYMMDD or --all"))
    todo = [d for d in check_days(days) if not (OUT / f"{d}.parquet").exists()]
    print(f"{len(days)} days, {len(todo)} to do", flush=True)
    with Pool(a.workers) as pool:
        for i, (d, n, s) in enumerate(pool.imap_unordered(one_day, todo), 1):
            print(f"[{i}/{len(todo)}] {d}: {n} (wallet, coin) rows in {s} s", flush=True)
