"""Section 6. When does the first wallet act? A base "acts / does not act" for one wallet of s06b (default: rank 1).

Sources: work/pass3/bars (5-second bars), work/pass3/fills (its fills), work/pass2/bursts (its events).
One row = (coin, instant t) every 5 s, on the days it trades that coin. Target: one of its taker events (taker share
>= 50 %, at least 0.5 minute of volume, single large orders included) starts within ]t, t + 30 s]; with its side and
its unbiased move at 5 min. Sample: every positive instant + 5 % of the others (weight 20), fixed seed.
Variables, all known at t (bars completed before t; exact position, which only changes through its own fills):
  pos_usd (its position, signed $), dt_fill (s since its last fill on the coin), ret_fill (bp since that fill),
  ret_30s, ret_1m, ret_5m, ret_15m, ret_60m (bp), btc_5m, vol_1m, vol_5m (volume / mean volume per minute over the last
  hour), dt_evt, sg_evt (its last event on this coin), n_evt_60m, dt_evt_all (its last event, all coins), hour, minute.
Lift = event rate in the decile / base rate (weighted). Combined conditions: thresholds read on the 150 days (in sample).

    python s06d_when_it_acts.py --rank 1
Output: work/acts/base_r01.parquet
"""
import argparse, warnings
import numpy as np, pandas as pd
from common import WORK, work, check_days, bp, show

STEP, HORIZON, RATE = 5_000, 30_000, 0.05
ap = argparse.ArgumentParser(); ap.add_argument("--rank", type=int, default=1); a = ap.parse_args()
USER = pd.read_parquet(WORK / "top_wallets.parquet").iloc[a.rank - 1].user
PAIRS = pd.read_parquet(WORK / "top_pairs.parquet"); COINS = set(PAIRS[PAIRS.user == USER].coin)
days = check_days(sorted(f.stem for f in (WORK / "pass3" / "fills").glob("*.parquet")))
rng = np.random.default_rng(a.rank); warnings.filterwarnings("ignore", category=RuntimeWarning)
print(f"wallet of rank {a.rank}, {len(COINS)} coins, {len(days)} days")


def bars(d):
    f = WORK / "pass3" / "bars" / f"{d}.parquet"
    if not f.exists():
        return pd.DataFrame(columns=["coin", "t5", "px", "no"])
    B = pd.read_parquet(f, columns=["coin", "t5", "px", "no"]); B["coin"] = B.coin.astype(str)
    return B[B.coin.isin(COINS | {"BTC"})]


def series(B, c):
    b = B[B.coin == c].sort_values("t5")
    return b.t5.to_numpy() + STEP, b.px.to_numpy(), np.concatenate([[0.0], np.cumsum(b.no.to_numpy())])     # bar end


def px_at(tf, px, t):
    i = np.searchsorted(tf, t, side="right") - 1
    return np.where(i >= 0, px[np.clip(i, 0, None)], np.nan)


def vol_at(tf, cum, t, d):
    return cum[np.searchsorted(tf, t, side="right")] - cum[np.searchsorted(tf, t - d, side="right")]


L, prev = [], None
for d in days:
    B = pd.concat([prev, bars(d)]) if prev is not None else bars(d); prev = bars(d)
    Fw = pd.read_parquet(WORK / "pass3" / "fills" / f"{d}.parquet")
    Fw = Fw[Fw.user.astype(str) == USER]; Fw = Fw.assign(coin=Fw.coin.astype(str)).sort_values(["coin", "t"])
    R = pd.read_parquet(WORK / "pass2" / "bursts" / f"{d}.parquet",
                        columns=["user", "coin", "side", "t0", "taker", "size", "n_orders", "p_pre", "p_post_300s"])
    E = R[(R.user == USER) & (R.taker >= .5) & (R["size"] >= .5)].sort_values("t0")
    E = E.assign(imp=E.side * bp(E.p_post_300s, E.p_pre))
    allt = E.t0.to_numpy()
    d0 = int(pd.Timestamp(d).value // 1_000_000); grid = d0 + STEP * np.arange(86_400_000 // STEP)
    tb_f, pb_f, _ = series(B, "BTC")
    for c in sorted(set(Fw.coin) & COINS):
        f = Fw[Fw.coin == c]; tf = f.t.to_numpy(); pos_after = (f.sp + f.side * f.sz).to_numpy(); sp = f.sp.to_numpy(); pxf = f.px.to_numpy()
        e = E[E.coin == c]; te = e.t0.to_numpy()
        k = np.searchsorted(te, grid, side="right")                       # next event after t
        lab = (k < len(te)) & ((te[np.clip(k, 0, len(te) - 1)] - grid) <= HORIZON) if len(te) else np.zeros(len(grid), bool)
        keep = lab | (rng.random(len(grid)) < RATE)
        t = grid[keep]; lab = lab[keep]; k = k[keep]
        tb, pxb, cum = series(B, c)
        p0 = px_at(tb, pxb, t)
        D = pd.DataFrame({"coin": c, "t": t, "lab": lab.astype(np.int8), "w": np.where(lab, 1.0, 1 / RATE)})
        kk = np.clip(k, 0, max(len(te) - 1, 0))
        D["lab_sg"] = np.where(lab, e.side.to_numpy()[kk] if len(te) else 0, 0)
        D["lab_imp"] = np.where(lab, e.imp.to_numpy()[kk] if len(te) else np.nan, np.nan)
        D["lab_n"] = np.where(lab, e.n_orders.to_numpy()[kk] if len(te) else 0, 0)
        i = np.searchsorted(tf, t, side="right")                          # fills already done at t
        pos = np.where(i > 0, pos_after[np.clip(i - 1, 0, None)], sp[np.clip(i, 0, len(sp) - 1)])
        D["pos_usd"] = pos * p0
        D["dt_fill"] = np.where(i > 0, (t - tf[np.clip(i - 1, 0, None)]) / 1000, np.nan)
        D["ret_fill"] = np.where(i > 0, (p0 / pxf[np.clip(i - 1, 0, None)] - 1) * 1e4, np.nan)
        for name, dd in (("30s", 30_000), ("1m", 60_000), ("5m", 300_000), ("15m", 900_000), ("60m", 3_600_000)):
            D[f"ret_{name}"] = (p0 / px_at(tb, pxb, t - dd) - 1) * 1e4
        D["btc_5m"] = (px_at(tb_f, pb_f, t) / px_at(tb_f, pb_f, t - 300_000) - 1) * 1e4
        v60 = vol_at(tb, cum, t, 3_600_000) / 60
        D["vol_1m"] = vol_at(tb, cum, t, 60_000) / v60; D["vol_5m"] = vol_at(tb, cum, t, 300_000) / 5 / v60
        ie = np.searchsorted(te, t, side="right")
        te_ = np.concatenate([[np.nan], te.astype(float)]); sg_ = np.concatenate([[0], e.side.to_numpy()])
        D["dt_evt"] = (t - te_[ie]) / 1000
        D["sg_evt"] = sg_[ie]
        D["n_evt_60m"] = ie - np.searchsorted(te, t - 3_600_000, side="right")
        it = np.searchsorted(allt, t, side="right"); to_ = np.concatenate([[np.nan], allt.astype(float)])
        D["dt_evt_all"] = (t - to_[it]) / 1000
        D["hour"] = (t // 3_600_000) % 24; D["minute"] = (t // 60_000) % 60; D["day"] = d
        L.append(D)
X = pd.concat(L, ignore_index=True).replace([np.inf, -np.inf], np.nan)
X.to_parquet(work("acts") / f"base_r{a.rank:02d}.parquet", index=False)

show()
base = (X.lab * X.w).sum() / X.w.sum()
print(f"{len(X):,} rows ({int(X.lab.sum()):,} positive), {X.w.sum():,.0f} instants represented; "
      f"base rate of an event within 30 s: {100 * base:.2f} %")
X["pos_abs"] = X.pos_usd.abs()
for v in ["pos_abs", "dt_fill", "ret_fill", "ret_30s", "ret_1m", "ret_5m", "ret_60m", "btc_5m", "vol_1m", "vol_5m", "dt_evt",
          "n_evt_60m", "dt_evt_all", "hour"]:
    s = X[[v, "lab", "w"]].dropna()
    q = s[v] if v == "hour" else pd.qcut(s[v].rank(method="first"), 10, labels=False) + 1
    g = s.assign(q=q, lw=s.lab * s.w).groupby("q").agg(lw=("lw", "sum"), w=("w", "sum"), med=(v, "median"))
    g["lift"] = g.lw / g.w / base
    print(f"\n{v}: decile -> median, lift\n{g[['med', 'lift']].T.to_string()}")

P = X[X.lab == 1]
ev = P.drop_duplicates(["coin", "lab_sg", "lab_imp", "lab_n"])                   # about one row per event
print(f"\nevents (approx.) {len(ev):,}; single orders {100 * (ev.lab_n == 1).mean():.1f} %, 2-5 orders "
      f"{100 * ev.lab_n.between(2, 5).mean():.1f} %, >= 6 orders {100 * (ev.lab_n >= 6).mean():.1f} %")
print("mean unbiased move (bp): single", f"{ev[ev.lab_n == 1].lab_imp.mean():.2f}", "; 2-5",
      f"{ev[ev.lab_n.between(2, 5)].lab_imp.mean():.2f}", "; >= 6", f"{ev[ev.lab_n >= 6].lab_imp.mean():.2f}",
      "; all", f"{ev.lab_imp.mean():.2f}")
m = P.pos_usd != 0
print(f"\nreduces its position: {100 * (np.sign(P.pos_usd[m]) == -P.lab_sg[m]).mean():.1f} %")
for lim in (60, 300, 1800):
    q = P.dt_evt <= lim
    print(f"same side as its previous event (<= {lim} s): {100 * (P.lab_sg[q] == P.sg_evt[q]).mean():.1f} % ({q.sum():,})")
for v in ("ret_5m", "ret_60m", "btc_5m"):
    strong = P[v].abs() >= X[v].abs().quantile(.9)
    print(f"in the direction of {v} when strong (top 10 %): {100 * (np.sign(P[v][strong]) == P.lab_sg[strong]).mean():.1f} %")

prec = lambda m: (X.lab[m] * X.w[m]).sum() / X.w[m].sum()
part = lambda m: X.w[m].sum() / X.w.sum()
a5 = X.ret_5m.abs() >= X.ret_5m.abs().quantile(.9)
C = {"n_evt_60m >= 12": X.n_evt_60m >= 12, "dt_evt <= 100 s": X.dt_evt <= 100, "|ret_5m| top 10 %": a5, "vol_5m >= 2": X.vol_5m >= 2}
C["n_evt_60m >= 12 and |ret_5m| top 10 %"] = C["n_evt_60m >= 12"] & a5
C["dt_evt <= 100 s and |ret_5m| top 10 %"] = C["dt_evt <= 100 s"] & a5
C["n_evt_60m >= 12 and dt_evt <= 100 s"] = C["n_evt_60m >= 12"] & C["dt_evt <= 100 s"]
C["the three"] = C["n_evt_60m >= 12"] & C["dt_evt <= 100 s"] & a5
C["the four (+ vol_5m >= 2)"] = C["the three"] & C["vol_5m >= 2"]
print("\nCombined conditions: precision (starts within 30 s), lift, share of instants")
for k, m in C.items():
    print(f"  {k:42s} {100 * prec(m):6.2f} %  lift {prec(m) / base:5.2f}  instants {100 * part(m):5.2f} %")
