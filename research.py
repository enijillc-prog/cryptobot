#!/usr/bin/env python3
"""
Multi-year check of the bot's strategy, one calendar year at a time.

For each coin and each year it runs the same strategy as crypto_bot.py on a
fresh 1,000 account and compares it with simply holding the coin. Each year is
run twice: with the kill switch as configured, and with it off (to see what the
raw strategy does when nothing stops it).

    python research.py --exchange kucoin --symbols BTC/USDT ETH/USDT --start-year 2022

Past results do not promise future results.
"""
import argparse
import sys
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np

import crypto_bot as b


def fetch_from(ex, symbol, timeframe, start_ms):
    tf_ms = ex.parse_timeframe(timeframe) * 1000
    since, rows = start_ms, []
    while True:
        batch = ex.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
        if len(batch) < 2:
            rows += batch
            break
        rows += batch
        if batch[-1][0] + tf_ms <= since:
            break
        since = batch[-1][0] + tf_ms
        if since > ex.milliseconds():
            break
    return b.to_frame(rows).iloc[:-1]


def year_ms(y):
    return int(datetime(y, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)


def run(df, s):
    acct, curve, d, in_market, halted_at = b.backtest(df, s)
    r = b.stats(acct, curve, d, s)
    r["halted"] = halted_at is not None
    r["in_market"] = 100 * in_market / len(curve)
    return r


def study(df, s, symbol, first_year):
    warm = s.ema_trend + 1
    free = replace(s, max_drawdown=0.0)
    last_year = datetime.fromtimestamp(df["ts"].iloc[-1] / 1000, timezone.utc).year
    print(f"\n================= {symbol} =================")
    print(f"Data: {df['time'].iloc[0]:%Y-%m-%d} to {df['time'].iloc[-1]:%Y-%m-%d}, {len(df)} hourly candles")
    print(f"{'year':<6}{'hold coin':>10}{'bot':>9}{'max DD':>8}{'trades':>7}{'PF':>6}{'kill?':>7}{'  |  no kill: bot':>17}{'max DD':>8}{'PF':>6}")
    rows = []
    for y in range(first_year, last_year + 1):
        ts = df["ts"].values
        i0 = int(np.searchsorted(ts, year_ms(y)))
        i1 = int(np.searchsorted(ts, year_ms(y + 1)))
        if i0 < warm or i1 - i0 < 24 * 30:
            continue
        part = df.iloc[i0 - warm:i1].reset_index(drop=True)
        g, f = run(part, s), run(part, free)
        rows.append((y, g, f))
        pf = lambda r: f"{r['pf']:.2f}" if r["trades"] and r["pf"] != float("inf") else "-"
        print(f"{y:<6}{g['hold']:>+9.1f}%{g['ret']:>+8.1f}%{g['max_dd']:>+7.1f}%{g['trades']:>7}{pf(g):>6}"
              f"{'YES' if g['halted'] else 'no':>7}{'  |  ':>5}{f['ret']:>+11.1f}%{f['max_dd']:>+7.1f}%{pf(f):>6}")
    if not rows:
        print("Not enough history.")
        return
    # one continuous run over everything, kill switch off, compounding
    i0 = int(np.searchsorted(df["ts"].values, year_ms(rows[0][0])))
    whole = run(df.iloc[i0 - warm:].reset_index(drop=True), free)
    up = [(y, g, f) for y, g, f in rows if g["hold"] > 0]
    down = [(y, g, f) for y, g, f in rows if g["hold"] <= 0]
    print(f"\nWhole period, kill switch off: bot {whole['ret']:+.1f}%, holding {whole['hold']:+.1f}%, "
          f"worst drawdown {whole['max_dd']:.1f}%, {whole['trades']} trades, profit factor {whole['pf']:.2f}, "
          f"in the market {whole['in_market']:.0f}% of the time")
    if up:
        print(f"Years the coin ROSE ({', '.join(str(y) for y, _, _ in up)}): bot averaged "
              f"{np.mean([f['ret'] for _, _, f in up]):+.1f}% vs holding {np.mean([g['hold'] for _, g, _ in up]):+.1f}%; "
              f"bot profitable in {sum(1 for _, _, f in up if f['ret'] > 0)} of {len(up)}")
    if down:
        print(f"Years the coin FELL ({', '.join(str(y) for y, _, _ in down)}): bot averaged "
              f"{np.mean([f['ret'] for _, _, f in down]):+.1f}% vs holding {np.mean([g['hold'] for _, g, _ in down]):+.1f}%; "
              f"bot profitable in {sum(1 for _, _, f in down if f['ret'] > 0)} of {len(down)}")


def main():
    p = argparse.ArgumentParser(description="Year-by-year check of the bot's strategy.")
    p.add_argument("--exchange", default="kucoin")
    p.add_argument("--symbols", nargs="+", default=["BTC/USDT", "ETH/USDT"])
    p.add_argument("--timeframe", default="1h")
    p.add_argument("--start-year", type=int, default=2022)
    p.add_argument("--selfcheck", action="store_true", help="run on made-up data instead of downloading")
    a = p.parse_args()
    s = b.Settings()
    print("Strategy settings: EMA %d/%d/%d, ATR x%.1f, ADX min %.0f, risk %.1f%% per trade, fee %.2f%%, kill switch %.0f%%"
          % (s.ema_fast, s.ema_slow, s.ema_trend, s.atr_mult, s.adx_min, s.risk_per_trade, s.fee, s.max_drawdown))
    if a.selfcheck:
        df = b.synthetic(30000)
        study(df, s, "MADE-UP DATA", 2023)
        return
    ex = b.make_exchange(a.exchange)
    for sym in a.symbols:
        try:
            df = fetch_from(ex, sym, a.timeframe, year_ms(a.start_year) - (s.ema_trend + 50) * 3_600_000)
        except Exception as e:
            print(f"\n{sym}: could not get data from {a.exchange}: {' '.join(str(e).split())[:200]}")
            continue
        study(df, s, sym, a.start_year)
    print("\nRESEARCH FINISHED")


if __name__ == "__main__":
    sys.exit(main())
