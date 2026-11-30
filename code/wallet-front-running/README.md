# Front-Running Large Wallets on Hyperliquid: replication code

Code for [Research note No. 01](../../papers/wallet-front-running/). One script per step of the note, in the order of its
sections; each script states its protocol (and, for pre-registered tests, its criterion) at the top and prints the
numbers quoted in the note. Figures in the note are drawn from these outputs.

## Data

All inputs are public.

| Source | What | Used by |
|---|---|---|
| Hyperliquid node fills (`node_fills_by_block`, hourly `.lz4` files, one folder per day) | every fill with both wallets, side, price, size, fee, `startPosition`, `crossed`, order id, client order id, builder, `twapId` | `s03a`, `s04a`, `s04c`, `s06c`, `s07a`, `s07b`, `s08`, `s09b` |
| `data.binance.vision`, daily `aggTrades` of USDT-margined futures | reference prices | `s07a`, `s07b`, `s08`, `s09b` |
| `public.bybit.com/trading`, daily trades of USDT perpetuals | reference prices | `s07a` |
| `https://api.hyperliquid.xyz/info`: `userRole`, `subAccounts`, `userFees`, `userNonFundingLedgerUpdates`, `spotMeta`, `meta` | roles, sub-accounts, spot token names | `s06e`, `s07b`, `s08`, `s09a --build` |

Frozen file in `data/`:

- `coin_reference.csv`: for each coin with R2/R3 taker events, its family (crypto perp, native spot, HIP-3 stocks and
  indices, HIP-3 commodities and FX, HIP-3 crypto), the Binance and Bybit USDT perp found at the start and the end of the
  period (`partial:` when only one of the two), an internal reference (the Hyperliquid perp of a spot token, other HIP-3
  deployers of the same asset), and the resulting reference class. Built by `python s09a_no_reference.py --build`
  (HEAD requests on the public daily files, no download); frozen because listings change over time.

## Running

```
pip install numpy pandas pyarrow lz4
export HL_FILLS=/path/to/node_fills_by_block     # one sub-folder per day, YYYYMMDD
export WALLET_WORK=/path/to/work                 # derived tables (about 35 GB)
```

The scripts that read raw fills are the slow ones (`s03a`, `s04a`, `s04c`, `s06c`, and the Hyperliquid side of `s07a`,
`s07b`, `s08`, `s09b`); the first four take `--all --workers N`. Run them in order:

| Section | Script | What it measures |
|---|---|---|
| 3 | `s03a_daily_pairs.py` | additive sums per (wallet, coin, day): volume, taker share, position, price move after fills |
| 3 | `s03b_ranking.py` | ranking of every pair, screening funnel, bot and manual classes |
| 4 | `s04a_bursts.py` | orders and bursts of the bot pairs, first measurement on minute closes |
| 4 | `s04b_minute_read.py` | impact by class, size and slicing; funnel of regular cells; makers |
| 4 | `s04c_pass2.py` | market prices around every burst and large order, without bias |
| 4 | `s04d_unbiased.py` | unbiased impact of sliced bursts; makers crossed and their rebound |
| 5 | `s05_follow.py` | following a large single order, and a burst after its k-th order |
| 6 | `s06a_context.py` | context before the bursts: trend, activity, position |
| 6 | `s06b_top_wallets.py` | cumulative impact by pair and by wallet; the 20 wallets |
| 6 | `s06c_pass3.py` | 5-second bars and fills of the 20 wallets |
| 6 | `s06d_when_it_acts.py` | when the first wallet acts: lifts and combined conditions |
| 6 | `s06e_entities.py` | profile of the first wallet; roles and entities of the 20 |
| 7 | `s07a_leadlag_first.py` | the first wallet against Binance and Bybit |
| 7 | `s07b_leadlag_top20.py` | the 20 wallets against Binance, with clustered intervals (Figure 8) |
| 8 | `s08_leadlag_all.py` | every R2/R3 wallet: lag before its takes, own impact; which venue leads, coin by coin |
| 9 | `s09a_no_reference.py` | markets without an external reference: universe and impact |
| 9 | `s09b_other_listing.py` | do their wallets follow another listing of the same asset? |
| | `s10_export_results.py` | the tables in `results/` |

The test of Section 9's last candidate (one wallet on a spot token native to Hyperliquid, tested on five fresh days
against the venue's own token) is described in the note; its script is not part of this package.

## Results

`results/` holds the tables most numbers rest on. Wallets appear only by their rank in the cumulative-impact ranking of
Section 6 and by entity letter; no address and no trade timestamp.

- `classes.csv`: pairs, wallets and volume by class and market type.
- `unbiased_bursts.csv`, `unbiased_makers.csv`: Section 4, unbiased moves by class, side and slicing or size, with
  day-by-day t statistics.
- `follow_large_orders.csv`, `follow_bursts.csv`: Section 5.
- `wallet_ranking.csv`: the 408 R2/R3 wallets by cumulative impact.
- `top20_takes.csv`: every take of the 20 wallets on the five days of Section 7, and the random instants, with the gap
  to Binance and the paths of both venues afterwards. Figure 8 can be recomputed from it.
- `all_wallets_leadlag.csv`, `leader_by_coin.csv`: Section 8.

## Notes

- Inference is by day: a t statistic is the mean of daily means over its standard error. Figure 8 uses a standard error
  clustered by (coin, day) instead, since the lead-lag tests cover five days only.
- Random instants use fixed seeds, so the controls are reproduced exactly when the scripts run in the order above.
- Roles and sub-account counts come from the live public endpoint; a master's sub-account list can change after the
  study.
- No wallet address appears in the code or in its printed output beyond what the public data contains.

Code released under the MIT licence; the note under CC BY 4.0.
