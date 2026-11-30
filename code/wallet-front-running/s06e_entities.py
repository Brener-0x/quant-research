"""Section 6. Who are the 20 wallets? Profile of the first one from its fills (work/pass3/fills, 150 days), and roles
from Hyperliquid's public info endpoint (userRole, subAccounts, userFees; fund movements before 2026-06 only).
Entities are the master accounts, lettered by their share of the cumulative impact (A = largest). Addresses are not
printed.

    python s06e_entities.py            (add --no-api to skip the public endpoint)
Output: work/entities.parquet
"""
import argparse
import numpy as np, pandas as pd
from common import WORK, info, show

ap = argparse.ArgumentParser(); ap.add_argument("--rank", type=int, default=1); ap.add_argument("--no-api", action="store_true")
a = ap.parse_args()
W = pd.read_parquet(WORK / "top_wallets.parquet").head(20).reset_index(drop=True)
USER = W.user.iloc[a.rank - 1]
END = int(pd.Timestamp("2026-06-01").value // 1_000_000)
show(); pd.options.display.float_format = "{:,.2f}".format

L = []
for f in sorted((WORK / "pass3" / "fills").glob("*.parquet")):
    D = pd.read_parquet(f); D = D[D.user.astype(str) == USER]
    L.append(D.assign(coin=D.coin.astype(str), fee_token=D.fee_token.astype(str)))
F = pd.concat(L, ignore_index=True).sort_values(["coin", "t"]); F["no"] = F.px * F.sz
F["usdc"] = F.fee_token == "USDC"
print(f"wallet of rank {a.rank}: {len(F):,} fills, {F.day.nunique()} days, {F.coin.nunique()} coins, notional {F.no.sum() / 1e6:,.1f} M$")
g = F[F.usdc].groupby("taker").agg(fills=("no", "size"), notional=("no", "sum"), fees=("fee", "sum"))
g["rate_bp"] = 1e4 * g.fees / g.notional; g.index = g.index.map({True: "taker", False: "maker"})
print("\n1. Maker / taker and fees (fills paid in USDC)\n", g)
print(f"taker share of notional: {100 * F[F.taker].no.sum() / F.no.sum():.1f} %")
pnl = F.pnl.sum(); fees = F[F.usdc].fee.sum()
print(f"\n2. Realised (closedPnl) {pnl:,.0f} $, fees {fees:,.0f}, net {pnl - fees:,.0f} = {1e4 * (pnl - fees) / F.no.sum():.2f} bp of notional")
pj = F.groupby("day").apply(lambda d: d.pnl.sum() - d[d.usdc].fee.sum())
print(f"winning days {100 * (pj > 0).mean():.0f} %; net per day: median {pj.median():,.0f}, mean {pj.mean():,.0f}")
F["pos"] = F.sp + F.side * F.sz; F["pos_usd"] = F.pos * F.px; F["sign"] = np.sign(F.pos)
ch = (F.sign != F.groupby("coin").sign.shift()) | (F.coin != F.coin.shift())
print(f"\n3. |position| median {F.pos_usd.abs().median():,.0f} $, p90 {F.pos_usd.abs().quantile(.9):,.0f}, max {F.pos_usd.abs().max():,.0f}")
print(f"share of fills where it crosses zero or flips: {100 * ch.mean():.2f} %")
print(f"BTC: long {100 * (F[F.coin == 'BTC'].pos > 0).mean():.2f} % of its BTC fills")

if not a.no_api:
    print("\n4. Public endpoint")
    r = info({"type": "userRole", "user": USER}); print("role:", r.get("role"))
    fe = info({"type": "userFees", "user": USER})
    print("fees:", {k: fe.get(k) for k in ("userCrossRate", "userAddRate", "activeStakingDiscount")})
    led = info({"type": "userNonFundingLedgerUpdates", "user": USER, "startTime": 1_704_067_200_000, "endTime": END})
    print("fund movements before 2026-06 by type:", pd.Series([u["delta"]["type"] for u in led]).value_counts().to_dict())
    L, masters = [], {}
    for i, w in W.iterrows():
        x = info({"type": "userRole", "user": w.user})
        role = x.get("role"); master = (x.get("data") or {}).get("master", w.user if role == "user" else "")
        L.append({"rank": i + 1, "user": w.user, "role": role, "master": master, "types": w.types, "pairs": w.pairs, "imp_cum": w.imp_cum})
    E = pd.DataFrame(L)
    for m in sorted(set(E.master) - {""}):
        masters[m] = [x.get("subAccountUser") for x in (info({"type": "subAccounts", "user": m}) or [])]
    tot = pd.read_parquet(WORK / "top_pairs.parquet").imp_cum.clip(lower=0).sum()
    E["share_%"] = 100 * E.imp_cum / tot
    E["subaccounts_of_master"] = E.master.map(lambda m: len(masters.get(m, [])))
    order = E.groupby("master")["share_%"].sum().sort_values(ascending=False).index
    E["entity"] = E.master.map({m: "ABCDEFGHIJKLMNOP"[i] for i, m in enumerate(order)})
    E.to_parquet(WORK / "entities.parquet", index=False)
    print("\nThe 20 wallets:\n", E[["rank", "role", "entity", "types", "pairs", "share_%", "subaccounts_of_master"]].to_string(index=False))
    print("\nBy entity:\n", E.groupby("entity").agg(wallets=("rank", list), share=("share_%", "sum"),
                                                    subaccounts=("subaccounts_of_master", "first")).to_string())
