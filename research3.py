#!/usr/bin/env python3
"""
Does the daily trend approach work outside crypto? Forex, gold, silver, stock indexes.

Two textbook strategies, settings fixed BEFORE running anything:
  A  Breakout     in when the close is above the highest close of the last 55 days,
                  out when it is below the lowest close of the last 20 days.
  B  200-day line in when the close is above its 200-day average, out when below.

Funds (gold, silver, stock indexes) are traded long-only: in the fund or in cash.
Currency pairs are traded both ways (buy the pair or sell it), because for a
pair "up" and "down" are equally tradable. No leverage: one unit of account
buys or sells one unit's worth.

  Development years: 2007-2017.   Final exam (held back): 2018 onwards.

A strategy passes on an instrument only if it is profitable in BOTH periods and
its two neighbouring settings agree; for funds its worst drop must also be at
least a quarter smaller than simply holding. Overnight financing on forex is
not modelled. Past results do not promise future results.

    python research3.py
"""
import argparse
import io
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

DEV = (2007, 2017)
EXAM_FROM = 2018
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"}

# name, yahoo symbol, stooq symbol, FRED series (closing prices only), kind, cost per trade side (fraction)
INSTRUMENTS = [
    ("EUR/USD", "EURUSD=X", "eurusd", "DEXUSEU", "fx", 0.0002),
    ("GBP/USD", "GBPUSD=X", "gbpusd", "DEXUSUK", "fx", 0.0002),
    ("USD/JPY", "USDJPY=X", "usdjpy", "DEXJPUS", "fx", 0.0002),
    ("AUD/USD", "AUDUSD=X", "audusd", "DEXUSAL", "fx", 0.0002),
    ("USD/ZAR", "USDZAR=X", "usdzar", "DEXSFUS", "fx", 0.0010),
    ("Gold (GLD fund)", "GLD", "gld.us", None, "fund", 0.0003),
    ("Silver (SLV fund)", "SLV", "slv.us", None, "fund", 0.0003),
    ("US 500 stocks (SPY fund)", "SPY", "spy.us", None, "fund", 0.0003),
    ("US tech 100 (QQQ fund)", "QQQ", "qqq.us", "NASDAQCOM", "fund", 0.0003),
]


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
        return r.read().decode("utf-8", "replace")


def from_yahoo(sym):
    for host in ("query1", "query2"):
        try:
            raw = json.loads(get(f"https://{host}.finance.yahoo.com/v8/finance/chart/{sym}"
                                 "?period1=946684800&period2=9999999999&interval=1d&events=div%2Csplit"))
            res = raw["chart"]["result"][0]
            q = res["indicators"]["quote"][0]
            df = pd.DataFrame({"ts": res["timestamp"], "open": q["open"], "high": q["high"],
                               "low": q["low"], "close": q["close"]})
            adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose")
            df = df.assign(adj=adj if adj else df["close"]).dropna()
            df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
            k = df["adj"] / df["close"]                       # fold dividends into prices
            for c in ("open", "high", "low", "close"):
                df[c] = df[c] * k
            df["date"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.normalize()
            return df.drop_duplicates("date").sort_values("date").reset_index(drop=True)[["date", "open", "high", "low", "close"]]
        except Exception as e:
            err = e
            time.sleep(2)
    raise RuntimeError(f"Yahoo: {err}")


def from_yfinance(sym):
    import yfinance as yf
    h = yf.Ticker(sym).history(start="2000-01-01", auto_adjust=True)
    if h is None or len(h) < 500:
        raise RuntimeError("yfinance: no usable data")
    df = pd.DataFrame({"date": pd.to_datetime(h.index, utc=True).normalize(), "open": h["Open"].values,
                       "high": h["High"].values, "low": h["Low"].values, "close": h["Close"].values}).dropna()
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    return df.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def from_fred(series):
    """Closing prices only. A signal is then traded at the NEXT day's close (one day slower)."""
    if not series:
        raise RuntimeError("FRED: no series for this instrument")
    txt = get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd=2000-01-01")
    df = pd.read_csv(io.StringIO(txt))
    df.columns = ["date", "close"]
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna()
    if len(df) < 500:
        raise RuntimeError("FRED: " + " ".join(txt.split())[:80])
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df["open"] = df["high"] = df["low"] = df["close"]
    return df.sort_values("date").reset_index(drop=True)[["date", "open", "high", "low", "close"]]


def from_stooq(sym):
    txt = get(f"https://stooq.com/q/d/l/?s={sym}&i=d")
    df = pd.read_csv(io.StringIO(txt)) if txt.lstrip().lower().startswith("date") else pd.DataFrame()
    df.columns = [c.lower() for c in df.columns]
    if "close" not in df.columns or len(df) < 500:
        raise RuntimeError("Stooq: " + " ".join(txt.split())[:80])
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df[df["date"] >= "2000-01-01"].dropna(subset=["open", "high", "low", "close"])
    return df.sort_values("date").reset_index(drop=True)[["date", "open", "high", "low", "close"]]


def clean(df):
    """Drop days whose close jumps more than 20% and snaps back next day (bad ticks in free data)."""
    c = df["close"]
    spike = ((c / c.shift(1) - 1).abs() > 0.20) & ((c.shift(-1) / c - 1).abs() > 0.15)
    return df[~spike].reset_index(drop=True), int(spike.sum())


# ------------------------------------------------------------------ signals
def sig_breakout(df, kind, enter=55, leave=20):
    c = df["close"]
    hi, lo = c.rolling(enter).max().shift(1), c.rolling(enter).min().shift(1)
    xhi, xlo = c.rolling(leave).max().shift(1), c.rolling(leave).min().shift(1)
    out, pos = np.zeros(len(df)), 0
    cv, hv, lv, xh, xl = c.values, hi.values, lo.values, xhi.values, xlo.values
    for i in range(len(df)):
        if np.isnan(hv[i]):
            continue
        if pos == 1 and cv[i] < xl[i]:
            pos = 0
        elif pos == -1 and cv[i] > xh[i]:
            pos = 0
        if pos == 0:
            if cv[i] > hv[i]:
                pos = 1
            elif kind == "fx" and cv[i] < lv[i]:
                pos = -1
        out[i] = pos
    return out


def sig_line(df, kind, n=200):
    c = df["close"]
    ma = c.rolling(n).mean()
    up = (c > ma).astype(float)
    down = (c < ma).astype(float) if kind == "fx" else 0.0
    return (up - down).where(ma.notna(), 0.0).values


STRATEGIES = {
    "A Breakout 55/20": (sig_breakout, [(55, 20), (40, 15), (70, 25)]),
    "B 200-day line": (sig_line, [(200,), (150,), (250,)]),
}


# --------------------------------------------------------------- simulation
def simulate(df, signal, cost):
    """Equity (start 1.0) marked at each close. Yesterday's signal is traded at today's open. No leverage."""
    o, c = df["open"].values, df["close"].values
    eq = np.ones(len(df))
    pos, trades, days_in = 0.0, 0, 0
    for i in range(1, len(df)):
        e, want = eq[i - 1], signal[i - 1]
        if want != pos:
            e *= 1 + pos * (o[i] / c[i - 1] - 1)              # carry the old position to the open
            e *= 1 - cost * abs(want - pos)                   # pay to change it
            trades += want != 0
            pos = want
            e *= 1 + pos * (c[i] / o[i] - 1)
        else:
            e *= 1 + pos * (c[i] / c[i - 1] - 1)
        days_in += pos != 0
        eq[i] = max(e, 1e-9)
    return eq, trades, days_in


def window(df, eq, y0, y1):
    d = df["date"]
    i0 = int(np.searchsorted(d.values, np.datetime64(f"{y0}-01-01")))
    i1 = int(np.searchsorted(d.values, np.datetime64(f"{y1 + 1}-01-01")))
    if i0 < 1 or i1 - i0 < 120:
        return None
    e = eq[i0 - 1:i1] / eq[i0 - 1]
    h = df["close"].values[i0 - 1:i1] / df["close"].values[i0 - 1]
    dd = lambda x: ((x - np.maximum.accumulate(x)) / np.maximum.accumulate(x)).min() * 100
    yrs = (i1 - i0) / 252
    return {"ret": (e[-1] - 1) * 100, "dd": dd(e), "hold": (h[-1] - 1) * 100, "hold_dd": dd(h),
            "yearly": (e[-1] ** (1 / yrs) - 1) * 100, "hold_yearly": (h[-1] ** (1 / yrs) - 1) * 100}


def study(name, df, kind, cost):
    last_year = df["date"].iloc[-1].year
    print(f"\n=========== {name}  ({'both directions' if kind == 'fx' else 'long only'}) ===========")
    print(f"Data {df['date'].iloc[0]:%Y-%m-%d} to {df['date'].iloc[-1]:%Y-%m-%d}, {len(df)} days")
    verdict, first = {}, True
    for sname, (fn, variants) in STRATEGIES.items():
        res = []
        for v in variants:
            eq, trades, days_in = simulate(df, fn(df, kind, *v), cost)
            res.append((v, trades, days_in, window(df, eq, *DEV), window(df, eq, EXAM_FROM, last_year)))
        v, trades, days_in, dev, exam = res[0]
        if dev is None or exam is None or any(r[3] is None or r[4] is None for r in res):
            print(f"{sname}: not enough history")
            verdict[sname] = None
            continue
        if first:
            first = False
            print(f"Holding it:        {DEV[0]}-{DEV[1]} {dev['hold']:+.0f}% ({dev['hold_yearly']:+.1f}%/yr, worst drop {dev['hold_dd']:.0f}%)   "
                  f"{EXAM_FROM}-{last_year} {exam['hold']:+.0f}% ({exam['hold_yearly']:+.1f}%/yr, worst drop {exam['hold_dd']:.0f}%)")
        ok_profit = dev["ret"] > 0 and exam["ret"] > 0
        ok_nb = all(r[3]["ret"] > 0 and r[4]["ret"] > 0 for r in res[1:])
        ok_dd = kind == "fx" or (dev["dd"] > 0.75 * dev["hold_dd"] and exam["dd"] > 0.75 * exam["hold_dd"])
        verdict[sname] = ok_profit and ok_nb and ok_dd
        why = [t for t, ok in (("profitable in both periods", ok_profit), ("neighbours agree", ok_nb),
                               ("worst drop a quarter smaller than holding", ok_dd)) if not ok]
        print(f"{sname:<18} {DEV[0]}-{DEV[1]} {dev['ret']:+.0f}% ({dev['yearly']:+.1f}%/yr, worst drop {dev['dd']:.0f}%)   "
              f"{EXAM_FROM}-{last_year} {exam['ret']:+.0f}% ({exam['yearly']:+.1f}%/yr, worst drop {exam['dd']:.0f}%)")
        print(f"   {trades} trades, in the market {100 * days_in / len(df):.0f}% of days; neighbours: "
              + "; ".join(f"{'/'.join(map(str, r[0]))}: {r[3]['ret']:+.0f}% then {r[4]['ret']:+.0f}%" for r in res[1:]))
        print("   RESULT: " + ("PASS" if verdict[sname] else "FAIL (not: " + "; not: ".join(why) + ")"))
    return verdict


def synthetic(n=6800, seed=5, drift=0.0003, vol=0.01):
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, vol, n) + 0.001 * np.sin(np.arange(n) / 150)
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.001, n))
    dates = pd.bdate_range("2000-01-03", periods=n, tz="UTC")
    return pd.DataFrame({"date": dates, "open": o, "high": np.maximum(o, c) * 1.003, "low": np.minimum(o, c) * 0.997, "close": c})


def main():
    p = argparse.ArgumentParser(description="Test daily trend strategies on forex, metals and stock indexes.")
    p.add_argument("--selfcheck", action="store_true", help="run on made-up data instead of downloading")
    a = p.parse_args()
    print(f"Rules fixed in advance. Development {DEV[0]}-{DEV[1]}, final exam {EXAM_FROM} onwards. No leverage.")
    verdicts = {}
    if a.selfcheck:
        verdicts["MADE-UP FUND"] = study("MADE-UP FUND", synthetic(), "fund", 0.0003)
        verdicts["MADE-UP PAIR"] = study("MADE-UP PAIR", synthetic(seed=9, drift=0.0), "fx", 0.0002)
    else:
        dead = set()
        for name, ysym, ssym, fsym, kind, cost in INSTRUMENTS:
            df, src, errs = None, "", []
            for label, fn, sym in (("yfinance", from_yfinance, ysym), ("Yahoo", from_yahoo, ysym),
                                   ("Stooq", from_stooq, ssym), ("FRED closing prices", from_fred, fsym)):
                if label in dead:
                    continue
                try:
                    df, src = fn(sym), label
                    break
                except Exception as e:
                    errs.append(f"{label}: {' '.join(str(e).split())[:90]}")
                    if label in ("yfinance", "Yahoo", "Stooq") and name == INSTRUMENTS[0][0]:
                        dead.add(label)              # refused on the first try: do not hammer it
            if df is None:
                print(f"\n{name}: no data ({' | '.join(errs) or 'every source already refused this server'})")
                verdicts[name] = {s: None for s in STRATEGIES}
                continue
            df, dropped = clean(df)
            v = study(name, df, kind, cost)
            print(f"   source: {src}" + (f", {dropped} bad price days removed" if dropped else ""))
            verdicts[name] = v
            time.sleep(1)
    print("\n======================= VERDICT =======================")
    mark = lambda x: "no data" if x is None else "PASS" if x else "FAIL"
    for name, v in verdicts.items():
        print(f"{name:<26}" + "   ".join(f"{s.split()[0]} {mark(v.get(s))}" for s in STRATEGIES))
    print("\nRESEARCH FINISHED")


if __name__ == "__main__":
    sys.exit(main())
