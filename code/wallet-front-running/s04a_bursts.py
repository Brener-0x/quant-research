"""Section 4. Orders and bursts of the bot pairs (R1, R2, R3 of work/classes.parquet), first measurement on minute closes.

One pass over the fills. Keeps the fills of the bot pairs; for every coin, the last price and the volume of each minute.
- Order = fills of one oid (wallet, coin). During = last fill against first fill, in the wallet's direction (bp).
- Burst = same-side orders of one wallet on one coin with less than 60 s between the end of an order and the start of
  the next (fixed before looking at results). During = last fill of the burst against its first fill; slicing = number
  of orders and coefficient of variation of their sizes.
- After = last trade of the minute (end + k), k = 1, 5, 30, against the last fill (bp, in its direction). This price is
  on a random side of the book while the wallet's own last fill is on the far side: Section 4 explains the bias and
  s04c removes it.
- Size = notional / average volume of one minute of the coin that day.
Output: work/bursts/<day>.parquet (every burst) and work/large_orders/<day>.parquet (orders of at least 2 minutes of
volume; smaller orders are only counted inside their burst).

    python s04a_bursts.py --day 20251015
    python s04a_bursts.py --all --workers 2
"""
import argparse, json, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
import lz4.frame
from common import WORK, GAP, work, analysis_days, check_days, hourly_files

OB, OO = work("bursts"), work("large_orders")
LARGE = 2.0
PAIRS = None


def init():
    global PAIRS
    V = pd.read_parquet(WORK / "classes.parquet", columns=["user", "coin", "cls"])
    V = V[V.cls.str.startswith("R")]
    PAIRS = set(zip(V.user, V.coin))


def one_day(day):
    t0 = time.time()
    price, vol = {}, {}
    code_u, code_c, chunks = {}, {}, []
    for f in hourly_files(day):
        U, C, T, PX, SZ, SG, CR, OID = ([] for _ in range(8))
        with lz4.frame.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                for u, e in json.loads(line)["events"]:
                    c = e["coin"]; t = e["time"]; px = float(e["px"]); sz = float(e["sz"])
                    k = (c, t // 60000)
                    price[k] = px; vol[k] = vol.get(k, 0.0) + px * sz
                    if (u, c) in PAIRS:
                        U.append(code_u.setdefault(u, len(code_u))); C.append(code_c.setdefault(c, len(code_c)))
                        T.append(t); PX.append(px); SZ.append(sz)
                        SG.append(1 if e["side"] == "B" else -1); CR.append(bool(e["crossed"])); OID.append(e["oid"])
        px_ = np.array(PX)
        chunks.append(pd.DataFrame({"u": np.array(U, dtype=np.int32), "c": np.array(C, dtype=np.int32),
                                    "t": np.array(T, dtype=np.int64), "px": px_, "no": px_ * np.array(SZ),
                                    "sg": np.array(SG, dtype=np.int8), "cr": np.array(CR, dtype=bool),
                                    "oid": np.array(OID, dtype=np.int64)}))
    P = pd.Series(price); P.index = pd.MultiIndex.from_tuples(P.index); P = P.sort_index()
    Vm = pd.Series(vol); Vm.index = pd.MultiIndex.from_tuples(Vm.index)
    vmin = (Vm.groupby(level=0).sum() / 2) / 1440                       # two sides per trade
    del price, vol, Vm
    D = pd.concat(chunks, ignore_index=True); del chunks
    D["user"] = pd.Categorical.from_codes(D.pop("u"), categories=list(code_u))
    D["coin"] = pd.Categorical.from_codes(D.pop("c"), categories=list(code_c))
    D = D.sort_values(["user", "coin", "t"], kind="stable")
    O = D.groupby(["user", "coin", "oid"], sort=False, observed=True).agg(t0=("t", "min"), t1=("t", "max"), side=("sg", "first"),
        notional=("no", "sum"), n=("t", "size"), px0=("px", "first"), px1=("px", "last"), taker=("cr", "mean")).reset_index()
    del D
    O = O.sort_values(["user", "coin", "t0"], kind="stable").reset_index(drop=True)
    O["user"] = O.user.astype(str); O["coin"] = O.coin.astype(str)
    O["during"] = O.side * (O.px1 / O.px0 - 1) * 1e4
    O["size"] = O.notional / O.coin.map(vmin).to_numpy()
    new = ((O.user != O.user.shift()) | (O.coin != O.coin.shift()) | (O.side != O.side.shift())
           | (O.t0 - O.t1.shift() > GAP)).to_numpy()
    O["r"] = np.cumsum(new)
    O["no2"] = O.notional ** 2
    R = O.groupby("r", sort=False).agg(user=("user", "first"), coin=("coin", "first"), side=("side", "first"),
        t0=("t0", "min"), t1=("t1", "max"), n_orders=("oid", "size"), n_fills=("n", "sum"), notional=("notional", "sum"),
        no2=("no2", "sum"), px0=("px0", "first"), px1=("px1", "last"), taker=("taker", "mean"),
        max_order=("notional", "max")).reset_index(drop=True)
    m = R.notional / R.n_orders
    R["cv_orders"] = np.sqrt((R.no2 / R.n_orders - m * m).clip(lower=0)) / m
    R["during"] = R.side * (R.px1 / R.px0 - 1) * 1e4
    R["size"] = R.notional / R.coin.map(vmin).to_numpy()

    def after(X, k):
        out = np.full(len(X), np.nan); target = X.t1.to_numpy() // 60000 + k
        for coin, idx in X.groupby("coin", sort=False, observed=True).indices.items():
            if coin not in P.index.get_level_values(0):
                continue
            g = P.loc[coin]; mins = g.index.to_numpy(); vals = g.to_numpy()
            i = np.searchsorted(mins, target[idx], side="right") - 1
            out[idx] = np.where(i >= 0, vals[np.clip(i, 0, None)], np.nan)
        return X.side.to_numpy() * (out / X.px1.to_numpy() - 1) * 1e4

    for k in (1, 5, 30):
        R[f"after{k}"] = after(R, k)
    R = R.drop(columns=["no2"]); R["day"] = day
    R.to_parquet(OB / f"{day}.parquet", index=False)
    G = O[O["size"] >= LARGE].drop(columns=["no2", "r"]).reset_index(drop=True)
    for k in (1, 5, 30):
        G[f"after{k}"] = after(G, k)
    G["day"] = day
    G.to_parquet(OO / f"{day}.parquet", index=False)
    return day, len(O), len(R), len(G), round(time.time() - t0, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--day"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=2); a = ap.parse_args()
    days = [a.day] if a.day else (analysis_days() if a.all else sys.exit("--day YYYYMMDD or --all"))
    todo = [d for d in check_days(days) if not (OB / f"{d}.parquet").exists()]
    print(f"{len(days)} days, {len(todo)} to do", flush=True)
    with Pool(a.workers, initializer=init) as pool:
        for i, (d, no, nr, ng, s) in enumerate(pool.imap_unordered(one_day, todo), 1):
            print(f"[{i}/{len(todo)}] {d}: {no} orders, {nr} bursts, {ng} large orders in {s} s", flush=True)
