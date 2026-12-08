#!/usr/bin/env python3
"""
Test of three classic DAILY trend strategies, with a held-back final exam.

All three are long-only, spot, no leverage, fully invested when "in" and in
cash when "out". A signal on one day's close is traded at the next day's open,
with fee and slippage on every trade.

  A  Breakout     buy when the close is above the highest high of the last 55
                  days; sell when it is below the lowest low of the last 20.
  B  200-day line buy when the close is above its 200-day average; sell below.
  C  50/200 cross buy when the 50-day average is above the 200-day; sell below.

The settings are the textbook ones and were fixed BEFORE running anything.
  Development years: 2019-2023.   Final exam (held back): 2024 onwards.

A strategy passes only if it is profitable in BOTH periods on BOTH coins, its
worst drop is clearly smaller than the coin's, and its two neighbouring
settings agree. Past results do not promise future results.

    python research2.py --exchange kucoin
"""
import argparse
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import crypto_bot as b

COST = 0.0015            # 0.10% fee + 0.05% slippage per side
DEV = (2019, 2023)
EXAM_FROM = 2024
DAY = 86_400_000


def year_ms(y):
    return int(datetime(y, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)


def fetch_daily(ex, symbol, start_ms):
    """Daily candles from start_ms to now; steps forward over any empty stretch."""
    rows, since, now = [], start_ms, ex.milliseconds()
    while since < now:
        batch = ex.fetch_ohlcv(symbol, "1d", since=since, limit=1000)
        batch = [r for r in batch if r[0] >= since]
        if not batch:
            since += 500 * DAY
            continue
        rows += batch
        since = batch[-1][0] + DAY
    return b.to_frame(rows).iloc[:-1]          # drop today's unfinished candle


# ------------------------------------------------------------------ signals
def sig_breakout(df, enter=55, leave=20):
    hi = df["high"].rolling(enter).max().shift(1)
    lo = df["low"].rolling(leave).min().shift(1)
    c = df["close"].values
    out, pos = np.zeros(len(df), dtype=bool), False
    for i in range(len(df)):
        if not pos and not np.isnan(hi.iloc[i]) and c[i] > hi.iloc[i]:
            pos = True
        elif pos and c[i] < lo.iloc[i]:
            pos = False
        out[i] = pos
    return out


def sig_line(df, n=200):
    return (df["close"] > df["close"].rolling(n).mean()).fillna(False).values


def sig_cross(df, fast=50, slow=200):
    c = df["close"]
    return (c.rolling(fast).mean() > c.rolling(slow).mean()).fillna(False).values


STRATEGIES = {
    "A Breakout 55/20": (sig_breakout, [(55, 20), (40, 15), (70, 25)]),
    "B 200-day line": (sig_line, [(200,), (150,), (250,)]),
    "C 50/200 cross": (sig_cross, [(50, 200), (40, 160), (60, 240)]),
}


# --------------------------------------------------------------- simulation
def simulate(df, signal):
    """Equity curve (start 1.0), marked at each close. Yesterday's signal trades at today's open."""
    o, c = df["open"].values, df["close"].values
    eq = np.ones(len(df))
    cash, qty, trades, days_in = 1.0, 0.0, 0, 0
    for i in range(1, len(df)):
        want = signal[i - 1]
        if want and qty == 0:
            qty, cash = cash / (o[i] * (1 + COST)), 0.0
            trades += 1
        elif not want and qty > 0:
            cash, qty = qty * o[i] * (1 - COST), 0.0
        days_in += qty > 0
        eq[i] = cash + qty * c[i]
    return eq, trades, days_in


def window(df, eq, y0, y1):
    """Return %, worst drop %, for the strategy and for holding, between two year boundaries."""
    ts = df["ts"].values
    i0 = int(np.searchsorted(ts, year_ms(y0)))
    i1 = int(np.searchsorted(ts, year_ms(y1 + 1)))
    if i1 - i0 < 30:
        return None
    i0 = max(i0, 1)
    e = eq[i0 - 1:i1] / eq[i0 - 1]
    h = df["close"].values[i0 - 1:i1] / df["close"].values[i0 - 1]
    dd = lambda x: ((x - np.maximum.accumulate(x)) / np.maximum.accumulate(x)).min() * 100
    return {"ret": (e[-1] - 1) * 100, "dd": dd(e), "hold": (h[-1] - 1) * 100, "hold_dd": dd(h)}


def study(df, symbol):
    last_year = datetime.fromtimestamp(df["ts"].iloc[-1] / 1000, timezone.utc).year
    years = list(range(DEV[0], last_year + 1))
    print(f"\n======================= {symbol} =======================")
    print(f"Data: {df['time'].iloc[0]:%Y-%m-%d} to {df['time'].iloc[-1]:%Y-%m-%d} ({len(df)} days)")
    passed = {}
    hold_line = None
    for name, (fn, variants) in STRATEGIES.items():
        results = []
        for v in variants:
            eq, trades, days_in = simulate(df, fn(df, *v))
            dev, exam = window(df, eq, *DEV), window(df, eq, EXAM_FROM, last_year)
            results.append((v, eq, trades, days_in, dev, exam))
        v, eq, trades, days_in, dev, exam = results[0]
        if dev is None or exam is None:
            print(f"\n{name}: not enough history.")
            passed[name] = False
            continue
        if hold_line is None:
            hold_line = True
            print(f"\nJust holding the coin:   development {dev['hold']:+.0f}% (worst drop {dev['hold_dd']:.0f}%)   "
                  f"final exam {exam['hold']:+.0f}% (worst drop {exam['hold_dd']:.0f}%)")
            print("  by year: " + "  ".join(f"{y} {window(df, eq, y, y)['hold']:+.0f}%" for y in years if window(df, eq, y, y)))
        print(f"\n{name}")
        print(f"  development {DEV[0]}-{DEV[1]}: {dev['ret']:+.0f}%  worst drop {dev['dd']:.0f}%")
        print(f"  final exam {EXAM_FROM}-{last_year}:  {exam['ret']:+.0f}%  worst drop {exam['dd']:.0f}%")
        print("  by year: " + "  ".join(f"{y} {window(df, eq, y, y)['ret']:+.0f}%" for y in years if window(df, eq, y, y)))
        print(f"  {trades} trades in all, in the market {100 * days_in / len(df):.0f}% of days")
        nb = "  neighbours: " + "; ".join(
            f"{'/'.join(map(str, r[0]))} -> dev {r[4]['ret']:+.0f}%, exam {r[5]['ret']:+.0f}%" for r in results[1:])
        print(nb)
        ok_profit = dev["ret"] > 0 and exam["ret"] > 0
        ok_dd = dev["dd"] > 0.75 * dev["hold_dd"] and exam["dd"] > 0.75 * exam["hold_dd"]   # drops are negative
        ok_nb = all(r[4]["ret"] > 0 and r[5]["ret"] > 0 for r in results[1:])
        passed[name] = ok_profit and ok_dd and ok_nb
        why = [t for t, ok in (("profitable in both periods", ok_profit),
                               ("worst drop at least a quarter smaller than holding", ok_dd),
                               ("neighbours agree", ok_nb)) if not ok]
        print("  RESULT: " + ("PASS" if passed[name] else "FAIL (not: " + "; not: ".join(why) + ")"))
    return passed


def synthetic_daily(n=3300, seed=3):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0005, 0.035, n) + 0.004 * np.sin(np.arange(n) / 120)
    c = 5000 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + abs(rng.normal(0, 0.01, n)))
    l = np.minimum(o, c) * (1 - abs(rng.normal(0, 0.01, n)))
    ts = np.arange(n) * DAY + year_ms(2018)
    return b.to_frame(np.c_[ts, o, h, l, c, np.ones(n)].tolist())


def main():
    p = argparse.ArgumentParser(description="Test three daily trend strategies with a held-back final exam.")
    p.add_argument("--exchange", default="kucoin")
    p.add_argument("--symbols", nargs="+", default=["BTC/USDT", "ETH/USDT"])
    p.add_argument("--selfcheck", action="store_true", help="run on made-up data instead of downloading")
    a = p.parse_args()
    print("Rules fixed in advance: textbook settings, cost %.2f%% per trade side, development %d-%d, final exam %d onwards."
          % (COST * 100, DEV[0], DEV[1], EXAM_FROM))
    verdicts = {}
    if a.selfcheck:
        verdicts["MADE-UP"] = study(synthetic_daily(), "MADE-UP DATA")
    else:
        ex = b.make_exchange(a.exchange)
        for sym in a.symbols:
            try:
                df = fetch_daily(ex, sym, year_ms(2017))
            except Exception as e:
                print(f"\n{sym}: could not get data from {a.exchange}: {' '.join(str(e).split())[:200]}")
                continue
            verdicts[sym] = study(df, sym)
    print("\n======================= VERDICT =======================")
    for name in STRATEGIES:
        marks = [f"{sym}: {'PASS' if v.get(name) else 'FAIL'}" for sym, v in verdicts.items()]
        overall = "PASSES" if verdicts and all(v.get(name) for v in verdicts.values()) else "does not pass"
        print(f"{name:<18} {overall:<14} ({', '.join(marks)})")
    print("\nRESEARCH FINISHED")


if __name__ == "__main__":
    sys.exit(main())
