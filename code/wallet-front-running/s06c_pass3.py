"""Section 6. Third pass over the fills, for the 20 wallets of s06b.

Output (work/pass3/<table>/<day>.parquet):
1. bars: 5-second bars of every coin of the 20 wallets (+ BTC, ETH, HYPE), taker side of each trade (one per trade):
   coin, t5 (bar start, ms), px (last trade of the bar), no (notional, $), n (trades). A missing bar = no trade.
2. fills: every fill of the 20 wallets (all coins): user, coin, t, px, sz, side, taker, oid, sp (startPosition),
   pnl (closedPnl), fee, fee_token. The position is rebuilt exactly: it only changes through its own fills.

    python s06c_pass3.py --day 20260415
    python s06c_pass3.py --all --workers 4
"""
import argparse, json, sys, time
from array import array
from multiprocessing import Pool
import numpy as np, pandas as pd
import lz4.frame
from common import WORK, work, analysis_days, check_days, hourly_files

OUT = {t: work("pass3", t) for t in ("bars", "fills")}
BAR = 5_000
USERS = COINS = None


def init():
    global USERS, COINS
    W = pd.read_parquet(WORK / "top_wallets.parquet").head(20)
    P = pd.read_parquet(WORK / "top_pairs.parquet", columns=["user", "coin"])
    USERS = set(W.user)
    COINS = set(P[P.user.isin(USERS)].coin) | {"BTC", "ETH", "HYPE"}


def one_day(day):
    t0 = time.time()
    MC, MT, MP, MN = [], array("q"), array("d"), array("d")
    F = {k: [] for k in ("user", "coin", "t", "px", "sz", "side", "taker", "oid", "sp", "pnl", "fee", "fee_token")}
    for f in hourly_files(day):
        with lz4.frame.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                for u, e in json.loads(line)["events"]:
                    c = e["coin"]
                    if e["crossed"] and c in COINS:
                        px = float(e["px"]); MC.append(c); MT.append(e["time"]); MP.append(px); MN.append(px * float(e["sz"]))
                    if u in USERS:
                        F["user"].append(u); F["coin"].append(c); F["t"].append(e["time"]); F["px"].append(float(e["px"]))
                        F["sz"].append(float(e["sz"])); F["side"].append(1 if e["side"] == "B" else -1); F["taker"].append(bool(e["crossed"]))
                        F["oid"].append(e["oid"]); F["sp"].append(float(e["startPosition"])); F["pnl"].append(float(e["closedPnl"]))
                        F["fee"].append(float(e["fee"])); F["fee_token"].append(e.get("feeToken", ""))
    M = pd.DataFrame({"coin": pd.Categorical(MC), "t": np.frombuffer(MT, dtype=np.int64), "px": np.frombuffer(MP, dtype=np.float64),
                      "no": np.frombuffer(MN, dtype=np.float64)})
    M["t5"] = M.t // BAR * BAR
    M = M.sort_values(["coin", "t"], kind="stable")
    B = M.groupby(["coin", "t5"], observed=True, sort=False).agg(px=("px", "last"), no=("no", "sum"), n=("px", "size")).reset_index()
    B["day"] = day
    Fd = pd.DataFrame(F); Fd["day"] = day
    for col in ("user", "coin", "fee_token"):
        Fd[col] = Fd[col].astype("category")
    B.to_parquet(OUT["bars"] / f"{day}.parquet", index=False)
    Fd.to_parquet(OUT["fills"] / f"{day}.parquet", index=False)
    return day, len(M), len(B), len(Fd), round(time.time() - t0, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--day"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    days = [a.day] if a.day else (analysis_days() if a.all else sys.exit("--day YYYYMMDD or --all"))
    todo = [d for d in check_days(days) if not (OUT["fills"] / f"{d}.parquet").exists()]
    print(f"{len(days)} days, {len(todo)} to do", flush=True)
    with Pool(a.workers, initializer=init) as pool:
        for i, (d, ne, nb, nf, s) in enumerate(pool.imap_unordered(one_day, todo), 1):
            print(f"[{i}/{len(todo)}] {d}: {ne} trades, {nb} bars, {nf} fills of the 20 wallets in {s} s", flush=True)
