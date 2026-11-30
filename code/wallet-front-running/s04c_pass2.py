"""Sections 4 to 6. Second pass over the fills: market prices around the bursts of the bot pairs, without bias.

Per day:
- every trade (taker side, one per trade): coin, time, price, notional -> the last trade before any instant and the
  volume over any window;
- the fills of the bot pairs (R1, R2, R3 of work/classes.parquet). Orders and bursts as in s04a (same-side orders less
  than 60 s apart).
Output (work/pass2/<table>/<day>.parquet):
1. bursts: every burst of at least 0.5 minute of volume (taker and maker)
   - p_pre (last trade before its first fill), p_pre60s, p_t1 (its own last fill), p_post_<d> = last trade at end + d,
     d = 1 s, 5 s, 30 s, 60 s, 300 s, 1800 s: unbiased move = side x (p_post / p_pre - 1)
   - context before t0, in its direction: ret_1m, 5m, 15m, 60m; ret_btc_5m; vol_1m, 5m, 60m (in minutes of the coin's
     mean volume); hour, weekday; pos_before (its position before, $, signed in its direction: > 0 = it adds); previous
     burst of the same wallet on this coin (gap in s, same side, taker), all sizes
2. burst_orders: every order k <= 50 of the kept bursts with at least 2 orders: time, price, notional, taker, and a
   follower's entry price at t1_k + 0.5 s and + 2 s
3. large: single orders of at least 2 minutes of volume: p_pre, p_post_<d>, follower entries at + 0.5 s and + 2 s

    python s04c_pass2.py --day 20260415
    python s04c_pass2.py --all --workers 4
"""
import argparse, json, sys, time
from array import array
from multiprocessing import Pool
import numpy as np, pandas as pd
import lz4.frame
from common import WORK, GAP, work, analysis_days, check_days, hourly_files

OUT = {t: work("pass2", t) for t in ("bursts", "burst_orders", "large")}
MIN_BURST, LARGE, K_MAX = 0.5, 2.0, 50
POSTS = {"1s": 1_000, "5s": 5_000, "30s": 30_000, "60s": 60_000, "300s": 300_000, "1800s": 1_800_000}
B = np.int64(1) << 42                    # key (coin, time) = coin * 2^42 + t
PAIRS = None


def init():
    global PAIRS
    V = pd.read_parquet(WORK / "classes.parquet", columns=["user", "coin", "cls"])
    V = V[V.cls.str.startswith("R")]
    PAIRS = set(zip(V.user, V.coin))


class Market:
    """trades of the day sorted by (coin, time): last price before an instant, volume over a window"""
    def __init__(self, c, t, p, n):
        k = c.astype(np.int64) * B + t
        o = np.argsort(k, kind="stable")
        self.k = k[o]; self.p = p[o]; self.c = c[o]
        self.cum = np.concatenate([[0.0], np.cumsum(n[o])])

    def price(self, c, t, inclusive=True):
        q = c.astype(np.int64) * B + t
        i = np.searchsorted(self.k, q, side="right" if inclusive else "left") - 1
        ok = (i >= 0) & (self.c[np.clip(i, 0, None)] == c)
        return np.where(ok, self.p[np.clip(i, 0, None)], np.nan)

    def volume(self, c, t, dt):
        q = c.astype(np.int64) * B
        return self.cum[np.searchsorted(self.k, q + t, side="left")] - self.cum[np.searchsorted(self.k, q + t - dt, side="left")]


def one_day(day):
    t0 = time.time()
    code_c, code_u = {}, {}
    MC, MT, MP, MN = array("h"), array("q"), array("d"), array("d")
    chunks = []
    for f in hourly_files(day):
        U, C, T, PX, SZ, SG, CR, OID, SP = (array("i"), array("h"), array("q"), array("d"), array("d"), array("b"),
                                           array("b"), array("q"), array("d"))
        with lz4.frame.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                for u, e in json.loads(line)["events"]:
                    c = e["coin"]; ci = code_c.setdefault(c, len(code_c)); t = e["time"]; px = float(e["px"]); sz = float(e["sz"])
                    cr = e["crossed"]
                    if cr:
                        MC.append(ci); MT.append(t); MP.append(px); MN.append(px * sz)
                    if (u, c) in PAIRS:
                        U.append(code_u.setdefault(u, len(code_u))); C.append(ci); T.append(t); PX.append(px); SZ.append(sz)
                        SG.append(1 if e["side"] == "B" else -1); CR.append(1 if cr else 0); OID.append(e["oid"])
                        SP.append(float(e["startPosition"]))
        px_ = np.frombuffer(PX, dtype=np.float64)
        chunks.append(pd.DataFrame({"u": np.frombuffer(U, dtype=np.int32), "c": np.frombuffer(C, dtype=np.int16),
            "t": np.frombuffer(T, dtype=np.int64), "px": px_, "no": px_ * np.frombuffer(SZ, dtype=np.float64),
            "sg": np.frombuffer(SG, dtype=np.int8), "cr": np.frombuffer(CR, dtype=np.int8).astype(bool),
            "oid": np.frombuffer(OID, dtype=np.int64), "sp": np.frombuffer(SP, dtype=np.float64)}).copy())
    M = Market(np.frombuffer(MC, dtype=np.int16).copy(), np.frombuffer(MT, dtype=np.int64).copy(),
               np.frombuffer(MP, dtype=np.float64).copy(), np.frombuffer(MN, dtype=np.float64).copy())
    n_trades = len(MT); del MC, MT, MP, MN
    vmin = np.bincount(M.c, weights=np.diff(M.cum), minlength=len(code_c)) / 1440      # mean volume of one minute
    btc = code_c.get("BTC", -1)

    D = pd.concat(chunks, ignore_index=True); del chunks
    D = D.sort_values(["u", "c", "t"], kind="stable")
    O = D.groupby(["u", "c", "oid"], sort=False).agg(t0=("t", "min"), t1=("t", "max"), side=("sg", "first"),
        notional=("no", "sum"), n=("t", "size"), px0=("px", "first"), px1=("px", "last"), taker=("cr", "mean"),
        sp=("sp", "first")).reset_index()
    del D
    O = O.sort_values(["u", "c", "t0"], kind="stable").reset_index(drop=True)
    O["size"] = O.notional / vmin[O.c.to_numpy()]
    new = ((O.u != O.u.shift()) | (O.c != O.c.shift()) | (O.side != O.side.shift()) | (O.t0 - O.t1.shift() > GAP)).to_numpy()
    O["r"] = np.cumsum(new)
    O["k"] = O.groupby("r").cumcount() + 1
    R = O.groupby("r", sort=False).agg(u=("u", "first"), c=("c", "first"), side=("side", "first"), t0=("t0", "min"),
        t1=("t1", "max"), n_orders=("oid", "size"), n_fills=("n", "sum"), notional=("notional", "sum"), px0=("px0", "first"),
        px1=("px1", "last"), taker=("taker", "mean"), sp=("sp", "first"), max_order=("notional", "max")).reset_index()
    R["size"] = R.notional / vmin[R.c.to_numpy()]
    same = (R.u == R.u.shift()) & (R.c == R.c.shift())
    R["prev_gap_s"] = np.where(same, (R.t0 - R.t1.shift()) / 1000, np.nan)
    R["prev_same_side"] = np.where(same, (R.side == R.side.shift()).astype(float), np.nan)
    R["prev_taker"] = np.where(same, (R.taker.shift() >= .5).astype(float), np.nan)
    R = R[R["size"] >= MIN_BURST].reset_index(drop=True)

    c = R.c.to_numpy().astype(np.int16); sg = R.side.to_numpy(); ta = R.t0.to_numpy(); tb = R.t1.to_numpy()
    R["p_pre"] = M.price(c, ta, inclusive=False)
    R["p_pre60s"] = M.price(c, ta - 60_000, inclusive=False)
    R["p_t1"] = R.px1
    for name, d in POSTS.items():
        R[f"p_post_{name}"] = M.price(c, tb + d)
    for name, d in (("1m", 60_000), ("5m", 300_000), ("15m", 900_000), ("60m", 3_600_000)):
        R[f"ret_{name}"] = sg * (R.p_pre / M.price(c, ta - d, inclusive=False) - 1) * 1e4
    if btc >= 0:
        cb = np.full(len(R), btc, dtype=np.int16)
        R["ret_btc_5m"] = sg * (M.price(cb, ta, inclusive=False) / M.price(cb, ta - 300_000, inclusive=False) - 1) * 1e4
    for name, d in (("1m", 60_000), ("5m", 300_000), ("60m", 3_600_000)):
        R[f"vol_{name}"] = M.volume(c, ta, d) / (d / 60_000) / vmin[c]
    R["hour"] = (ta // 3_600_000) % 24
    R["weekday"] = pd.to_datetime(ta, unit="ms").dayofweek
    R["pos_before"] = sg * R.sp * R.px0
    G = O[O.r.isin(R.r[R.n_orders >= 2]) & (O.k <= K_MAX)].copy()
    cg = G.c.to_numpy().astype(np.int16)
    G["p_follow_500ms"] = M.price(cg, G.t1.to_numpy() + 500)
    G["p_follow_2s"] = M.price(cg, G.t1.to_numpy() + 2_000)
    G = G[["r", "k", "t0", "t1", "notional", "n", "px0", "px1", "taker", "p_follow_500ms", "p_follow_2s"]]
    X = O[O["size"] >= LARGE].copy()
    cx = X.c.to_numpy().astype(np.int16); tx0 = X.t0.to_numpy(); tx1 = X.t1.to_numpy()
    X["p_pre"] = M.price(cx, tx0, inclusive=False)
    for name, d in POSTS.items():
        X[f"p_post_{name}"] = M.price(cx, tx1 + d)
    X["p_follow_500ms"] = M.price(cx, tx1 + 500)
    X["p_follow_2s"] = M.price(cx, tx1 + 2_000)
    for name, d in (("1m", 60_000), ("5m", 300_000)):
        X[f"ret_{name}"] = X.side.to_numpy() * (X.p_pre / M.price(cx, tx0 - d, inclusive=False) - 1) * 1e4

    users = np.array(list(code_u)); coins = np.array(list(code_c))
    for T_ in (R, X):
        T_["user"] = users[T_.u.to_numpy()]; T_["coin"] = coins[T_.c.to_numpy()]; T_.drop(columns=["u", "c"], inplace=True)
        T_["day"] = day
    G["day"] = day
    R.to_parquet(OUT["bursts"] / f"{day}.parquet", index=False)
    G.to_parquet(OUT["burst_orders"] / f"{day}.parquet", index=False)
    X.drop(columns=["r", "k"]).to_parquet(OUT["large"] / f"{day}.parquet", index=False)
    return day, n_trades, len(R), len(G), len(X), round(time.time() - t0, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--day"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    days = [a.day] if a.day else (analysis_days() if a.all else sys.exit("--day YYYYMMDD or --all"))
    todo = [d for d in check_days(days) if not (OUT["bursts"] / f"{d}.parquet").exists()]
    print(f"{len(days)} days, {len(todo)} to do", flush=True)
    with Pool(a.workers, initializer=init) as pool:
        for i, (d, ne, nr, ng, nx, s) in enumerate(pool.imap_unordered(one_day, todo), 1):
            print(f"[{i}/{len(todo)}] {d}: {ne} trades, {nr} bursts, {ng} burst orders, {nx} large orders in {s} s", flush=True)
