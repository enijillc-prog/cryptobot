#!/usr/bin/env python3
"""
Trend-following bot v5 (crypto, plus stock funds via Yahoo prices): BACKTEST and PAPER (demo) trading only.

It never places real orders and needs no API keys. It reads public price
candles from an exchange, decides when to enter and exit, and tracks a
simulated balance.

Setup (Python 3.9+):
    pip install ccxt pandas numpy

Commands
    python crypto_bot.py selftest      check the bot's own logic (run this first)
    python crypto_bot.py settings      list every setting and its value
    python crypto_bot.py backtest      test the strategy on past data
    python crypto_bot.py robust        backtest 9 nearby settings to see if results hold up
    python crypto_bot.py paper         trade live prices with fake money (use watchdog.py to run it)

Common flags:  --symbol BTC/USDT --timeframe 1h --candles 8000
Change any setting with a flag, e.g.  --risk-per-trade 0.5 --max-drawdown 8

HOW IT DECIDES (long only, spot, no leverage)
  Enter, on a closed candle, only if ALL are true:
    - fast EMA above slow EMA, and price above the long trend EMA
    - ADX above its minimum (the market is trending, not drifting sideways)
    - ATR as a % of price below its maximum (the market is not in chaos)
    - no risk guard is blocking new trades
  Re-enter after being stopped out if the uptrend is still intact and price
  closes above the high of the trade that was stopped.
  Exit when:
    - price hits the trailing stop (highest close since entry minus ATR x multiple)
    - or the fast EMA drops back below the slow EMA
  Size: each trade risks a fixed % of the account between entry and stop.

SECOND STRATEGY: --strategy breakout (meant for --timeframe 1d)
  Enter when a candle closes above the highest high of the previous 55 candles.
  Exit when a candle closes below the lowest low of the previous 20 candles.
  Size: a fixed share of the account (--max-position, e.g. 50 for half).
  It has no intraday stop: exits happen only after a close below the exit
  level, which is the rule that was tested. The kill switch still applies.

THIRD STRATEGY: --strategy line (meant for --timeframe 1d)
  In while the close is above its 200-candle average, out when it closes below.
  Same sizing and exit handling as the breakout.

STOCK FUNDS: --exchange yahoo --symbol SPY --timeframe 1d
  Reads daily prices from Yahoo Finance (needs: pip install yfinance).

RISK GUARDS
    - Kill switch: account falls X% from its peak -> close everything, stop for good.
    - Daily loss limit: account down X% since 00:00 UTC -> no new trades that day.
      (It does not close an open trade; the trailing stop protects that.)
    - Losing streak: N losses in a row -> no new trades for H hours.

These limit losses; they cannot make losses impossible. A stop can be jumped
in a crash. A good backtest does not promise future results.
"""
import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass, fields, replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd

DAY_MS = 86_400_000


# ----------------------------------------------------------------- settings
@dataclass
class Settings:
    # strategy
    ema_fast: int = 20
    ema_slow: int = 50
    ema_trend: int = 200
    atr_period: int = 14
    atr_mult: float = 3.0
    adx_period: int = 14
    adx_min: float = 20.0
    max_atr_pct: float = 5.0
    reentry: int = 1
    strategy: str = "trend"
    breakout_enter: int = 55
    breakout_exit: int = 20
    line_period: int = 200
    # money management (percent values)
    start_cash: float = 1000.0
    risk_per_trade: float = 1.0
    max_position: float = 100.0
    fee: float = 0.1
    slippage: float = 0.05
    stop_slippage: float = 0.2
    # risk guards (percent values; 0 turns a guard off)
    max_drawdown: float = 10.0
    daily_loss_limit: float = 2.0
    max_loss_streak: int = 3
    streak_pause_hours: float = 24.0


HELP = {
    "ema_fast": "fast EMA length (entry/exit timing)",
    "ema_slow": "slow EMA length (entry/exit timing)",
    "ema_trend": "long EMA length; only buy above it",
    "atr_period": "ATR length (volatility measure)",
    "atr_mult": "stop distance = ATR x this; bigger = wider stop, smaller position",
    "adx_period": "ADX length (trend strength measure)",
    "adx_min": "only enter if ADX is above this; 0 = off",
    "max_atr_pct": "skip entries if ATR is above this %% of price; 0 = off",
    "reentry": "1 = re-enter a still-valid uptrend after a stop-out; 0 = off",
    "strategy": "trend = hourly EMA trend-following; breakout = buy new highs, sell new lows; line = above/below a long average (breakout and line: use with 1d)",
    "line_period": "line: length of the average the close is compared with",
    "breakout_enter": "breakout: buy on a close above the highest high of this many candles",
    "breakout_exit": "breakout: sell on a close below the lowest low of this many candles",
    "start_cash": "starting simulated balance",
    "risk_per_trade": "%% of account risked per trade",
    "max_position": "max %% of account in one position (breakout: the share invested per trade)",
    "fee": "%% exchange fee per side",
    "slippage": "%% assumed slippage on normal entries and exits",
    "stop_slippage": "%% assumed slippage when a stop or the kill switch sells (worse fills)",
    "max_drawdown": "KILL SWITCH: stop for good if account falls this %% from its peak; 0 = off",
    "daily_loss_limit": "no new trades for the day after losing this %% since 00:00 UTC; 0 = off",
    "max_loss_streak": "pause after this many losses in a row; 0 = off",
    "streak_pause_hours": "length of the losing-streak pause",
}


# --------------------------------------------------------------------- data
class YahooDaily:
    """Daily prices for stocks and funds from Yahoo Finance, shaped like a ccxt exchange."""
    id = "yahoo"

    def parse_timeframe(self, tf):
        if tf != "1d":
            raise ValueError("the yahoo price source only supports --timeframe 1d")
        return 86400

    def milliseconds(self):
        return int(time.time() * 1000)

    def fetch_ohlcv(self, symbol, timeframe="1d", since=None, limit=None):
        import yfinance as yf
        self.parse_timeframe(timeframe)
        if since is None:
            start = datetime.fromtimestamp(time.time() - (limit or 500) * 1.6 * 86400, timezone.utc)
        else:
            start = datetime.fromtimestamp(since / 1000 - 3 * 86400, timezone.utc)
        h = yf.Ticker(symbol).history(start=start.strftime("%Y-%m-%d"), auto_adjust=True)
        if h is None or len(h) == 0:
            raise RuntimeError(f"Yahoo returned no prices for {symbol}")
        h = h.dropna(subset=["Open", "High", "Low", "Close"])
        rows = [[int(t.timestamp() * 1000), float(o), float(hi), float(lo), float(c), float(v)]
                for t, o, hi, lo, c, v in zip(h.index, h["Open"], h["High"], h["Low"], h["Close"], h["Volume"])
                if o > 0 and c > 0]
        if since is not None:
            rows = [r for r in rows if r[0] >= since]
            return rows[:limit] if limit else rows
        return rows[-limit:] if limit else rows


def make_exchange(name):
    if name == "yahoo":
        return YahooDaily()
    import ccxt
    if not hasattr(ccxt, name):
        sys.exit(f"Unknown exchange '{name}'. Try binance, bybit, kucoin, okx.")
    return getattr(ccxt, name)({"enableRateLimit": True})


def to_frame(rows):
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df["ts"] = df["ts"].astype("int64")
    df["time"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df


def fetch_history(ex, symbol, timeframe, candles):
    tf_ms = ex.parse_timeframe(timeframe) * 1000
    since = ex.milliseconds() - (candles + 1) * tf_ms
    rows = []
    while len(rows) <= candles:
        batch = ex.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
        rows += batch
        if len(batch) < 2:
            break
        since = batch[-1][0] + tf_ms
    return to_frame(rows).iloc[:-1]          # drop the candle that is still forming


def load_csv(path):
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    missing = [c for c in ("open", "high", "low", "close") if c not in df.columns]
    if missing:
        sys.exit(f"CSV is missing columns: {missing}")
    if "ts" not in df.columns:
        df["ts"] = np.arange(len(df)) * 3_600_000
    if "volume" not in df.columns:
        df["volume"] = 0.0
    return to_frame(df[["ts", "open", "high", "low", "close", "volume"]].values.tolist())


def synthetic(n=6000, seed=7):
    """Made-up price series for self-tests only. Says nothing about real markets."""
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0001, 0.008, n) + 0.002 * np.sin(np.arange(n) / 300)
    c = 20000 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + abs(rng.normal(0, 0.003, n)))
    l = np.minimum(o, c) * (1 - abs(rng.normal(0, 0.003, n)))
    ts = np.arange(n) * 3_600_000 + 1_700_000_000_000
    return to_frame(np.c_[ts, o, h, l, c, np.ones(n)].tolist())


# --------------------------------------------------------------- indicators
def closes_only(s):
    """Strategies that act only on candle closes: no intraday stop, fixed-share sizing."""
    return s.strategy in ("breakout", "line")


def warmup(s):
    """Candles needed before signals are allowed."""
    return {"breakout": s.breakout_enter, "line": s.line_period}.get(s.strategy, s.ema_trend) + 1


def add_indicators(df, s):
    df = df.copy()
    c, h, l = df["close"], df["high"], df["low"]
    df["ema_fast"] = c.ewm(span=s.ema_fast, adjust=False).mean()
    df["ema_slow"] = c.ewm(span=s.ema_slow, adjust=False).mean()
    df["ema_trend"] = c.ewm(span=s.ema_trend, adjust=False).mean()

    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / s.atr_period, adjust=False).mean()
    df["atr_pct"] = 100 * df["atr"] / c

    # ADX (Wilder): how strong the trend is, regardless of direction
    up, down = h.diff(), -l.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    a = 1 / s.adx_period
    tr_s = tr.ewm(alpha=a, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=a, adjust=False).mean() / tr_s
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=a, adjust=False).mean() / tr_s
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["adx"] = dx.ewm(alpha=a, adjust=False).mean().fillna(0)

    if s.strategy == "breakout":
        hi = h.rolling(s.breakout_enter).max().shift(1)       # highest high BEFORE this candle
        lo = l.rolling(s.breakout_exit).min().shift(1)        # lowest low BEFORE this candle
        df["exit_level"] = lo
        df["enter"] = c > hi
        df["ok"] = df["enter"]
        df["exit"] = c < lo
        df.loc[df.index[: warmup(s)], ["ok", "enter", "exit"]] = False
        return df
    if s.strategy == "line":
        avg = c.rolling(s.line_period).mean()
        df["exit_level"] = avg
        df["enter"] = c > avg
        df["ok"] = df["enter"]
        df["exit"] = c < avg
        df.loc[df.index[: warmup(s)], ["ok", "enter", "exit"]] = False
        return df
    df["exit_level"] = np.nan

    ok = (df["ema_fast"] > df["ema_slow"]) & (c > df["ema_trend"])
    if s.adx_min > 0:
        ok &= df["adx"] >= s.adx_min
    if s.max_atr_pct > 0:
        ok &= df["atr_pct"] <= s.max_atr_pct
    df["ok"] = ok                                        # all entry conditions hold
    df["enter"] = ok & ~ok.shift(1, fill_value=False)    # first candle where they line up
    df["exit"] = df["ema_fast"] < df["ema_slow"]
    df.loc[df.index[: s.ema_trend + 1], ["ok", "enter", "exit"]] = False   # warm-up period
    return df


def fmt(ts):
    return datetime.fromtimestamp(ts / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")


# ------------------------------------------------------------ paper account
class Account:
    """Simulated spot account with one long position at most, plus the risk guards."""

    def __init__(self, s, state=None):
        self.s = s
        self.start_cash = s.start_cash
        self.cash = s.start_cash
        self.qty = self.entry = self.entry_cost = self.stop = self.high = 0.0
        self.entry_ts = 0
        self.last_exit_high = 0.0        # high of the last stopped-out trade (for re-entry)
        self.trades = []
        # guards
        self.peak = s.start_cash
        self.halted = False
        self.day = -1
        self.day_start = s.start_cash
        self.loss_streak = 0
        self.pause_until = 0
        self.blocked = {"daily loss limit": 0, "losing streak": 0}
        if state:
            self.__dict__.update(state)

    def state(self):
        d = dict(self.__dict__)
        d.pop("s")
        return d

    def equity(self, price):
        return self.cash + self.qty * price

    # ---- guards
    def _roll_day(self, ts, equity):
        day = int(ts // DAY_MS)
        if day != self.day:
            self.day, self.day_start = day, equity

    def kill_floor(self):
        """Equity level at which the kill switch trips, or None if it is off."""
        return self.peak * (1 - self.s.max_drawdown / 100) if self.s.max_drawdown > 0 else None

    def update_guards(self, ts, equity):
        """Call once per closed candle. Returns True the moment the kill switch trips."""
        self._roll_day(ts, equity)
        self.peak = max(self.peak, equity)
        floor = self.kill_floor()
        if not self.halted and floor is not None and equity <= floor:
            self.halted = True
            return True
        return False

    def entry_block(self, ts, equity):
        """Reason new trades are blocked right now, or None."""
        s = self.s
        self._roll_day(ts, equity)               # a new day starts with a clean slate
        if self.halted:
            return "kill switch"
        if s.daily_loss_limit > 0 and equity <= self.day_start * (1 - s.daily_loss_limit / 100):
            return "daily loss limit"
        if ts < self.pause_until:
            return "losing streak"
        return None

    def wants_reentry(self, ok, close):
        return bool(self.s.reentry and ok and self.last_exit_high > 0 and close > self.last_exit_high)

    # ---- orders
    def buy(self, price, atr, ts, level=None):
        s = self.s
        fill = price * (1 + s.slippage / 100)
        cap = self.cash * min(s.max_position, 100) / 100
        if closes_only(s):
            stop = level                                         # the exit level, not an intraday stop
            if stop is None or not 0 < stop < fill:
                return False
            qty = cap / (fill * (1 + s.fee / 100))               # a fixed share of the account
        else:
            stop = fill - s.atr_mult * atr
            if atr <= 0 or stop <= 0:
                return False
            qty = self.cash * (s.risk_per_trade / 100) / (fill - stop)
            qty = min(qty, cap / (fill * (1 + s.fee / 100)))     # never borrow
        if qty <= 0:
            return False
        cost = qty * fill * (1 + s.fee / 100)
        self.cash -= cost
        self.qty, self.entry, self.entry_cost = qty, fill, cost
        self.entry_ts, self.stop, self.high = int(ts), stop, fill
        self.last_exit_high = 0.0
        return True

    def sell(self, price, ts, reason):
        s = self.s
        forced = reason in ("stop", "kill switch")
        fill = price * (1 - (s.stop_slippage if forced else s.slippage) / 100)
        proceeds = self.qty * fill * (1 - s.fee / 100)
        pnl = proceeds - self.entry_cost
        self.cash += proceeds
        trade = {"entry_time": fmt(self.entry_ts), "exit_time": fmt(ts),
                 "entry": round(self.entry, 8), "exit": round(fill, 8),
                 "qty": round(self.qty, 8), "pnl": round(pnl, 4),
                 "pnl_pct": round(100 * pnl / self.entry_cost, 3), "reason": reason,
                 "entry_ts": int(self.entry_ts), "exit_ts": int(ts)}
        self.trades.append(trade)
        if pnl > 0:
            self.loss_streak = 0
        else:
            self.loss_streak += 1
            if s.max_loss_streak > 0 and self.loss_streak >= s.max_loss_streak:
                self.pause_until = int(ts + s.streak_pause_hours * 3_600_000)
                self.loss_streak = 0
        self.last_exit_high = self.high if reason == "stop" else 0.0
        self.qty = self.entry = self.entry_cost = self.stop = self.high = 0.0
        self.entry_ts = 0
        return trade

    def trail(self, close, atr, level=None):
        """Trend: raise the stop as price makes new highs; it never moves down.
        Breakout: track the current exit level (the lowest low of recent candles)."""
        self.high = max(self.high, close)
        if closes_only(self.s):
            if level is not None and 0 < level < self.high:
                self.stop = float(level)
        else:
            self.stop = max(self.stop, self.high - self.s.atr_mult * atr)


# ----------------------------------------------------------------- backtest
def backtest(df, s):
    df = add_indicators(df, s)
    acct = Account(s)
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    atr, enter, exit_, ok, ts, lvl = (df[k].values for k in ("atr", "enter", "exit", "ok", "ts", "exit_level"))
    hard_stop = not closes_only(s)                 # breakout and line exit on closes only
    curve, in_market, halted_at = [], 0, None
    for i in range(1, len(df)):
        # 1) act at this candle's open on what the previous closed candle said
        if acct.qty > 0 and acct.halted:
            acct.sell(o[i], ts[i], "kill switch")
        elif acct.qty > 0 and exit_[i - 1]:
            acct.sell(o[i], ts[i], "trend ended")
        elif acct.qty == 0 and (enter[i - 1] or acct.wants_reentry(ok[i - 1], c[i - 1])):
            why = acct.entry_block(ts[i], acct.cash)
            if why is None:
                acct.buy(o[i], atr[i - 1], ts[i], lvl[i - 1])
            elif why in acct.blocked:
                acct.blocked[why] += 1
        # 2) during the candle: trailing stop (a gap below the stop fills at the open)
        if hard_stop and acct.qty > 0 and l[i] <= acct.stop:
            acct.sell(min(acct.stop, o[i]), ts[i], "stop")
        # 3) during the candle: kill switch at the price where the drawdown limit is crossed
        floor = acct.kill_floor()
        if acct.qty > 0 and floor is not None and acct.equity(l[i]) <= floor:
            acct.sell(min((floor - acct.cash) / acct.qty, o[i]), ts[i], "kill switch")
            acct.halted, halted_at = True, ts[i]
        # 4) at the close: move the stop up, then check the guards
        if acct.qty > 0:
            acct.trail(c[i], atr[i], lvl[i])
            in_market += 1
        if not ok[i]:
            acct.last_exit_high = 0.0
        eq = acct.equity(c[i])
        if acct.update_guards(ts[i], eq):
            halted_at = ts[i]
        curve.append(eq)
    return acct, np.array(curve), df, in_market, halted_at


def stats(acct, curve, df, s):
    start, end = s.start_cash, curve[-1]
    peak = np.maximum.accumulate(curve)
    pnls = [x["pnl"] for x in acct.trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    mid = len(curve) // 2
    streak = worst = 0
    for p in pnls:
        streak = streak + 1 if p <= 0 else 0
        worst = max(worst, streak)
    w = min(warmup(s), len(df) - 1)
    return {
        "ret": (end / start - 1) * 100,
        "max_dd": ((curve - peak) / peak).min() * 100,
        "hold": (df["close"].iloc[-1] / df["close"].iloc[w] - 1) * 100,
        "half1": (curve[mid] / start - 1) * 100,
        "half2": (curve[-1] / curve[mid] - 1) * 100,
        "trades": len(pnls), "wins": wins, "losses": losses, "worst_streak": worst,
        "pf": sum(wins) / abs(sum(losses)) if losses and sum(losses) != 0 else float("inf"),
    }


def report(acct, curve, df, s, in_market, halted_at):
    r = stats(acct, curve, df, s)
    wins, losses = r["wins"], r["losses"]
    print("\n================ BACKTEST RESULT ================")
    print(f"Period           : {df['time'].iloc[0]:%Y-%m-%d} to {df['time'].iloc[-1]:%Y-%m-%d} ({len(df)} candles)")
    print(f"Start balance    : {s.start_cash:,.2f}")
    print(f"End balance      : {curve[-1]:,.2f}   ({r['ret']:+.2f}%)")
    print(f"Buy and hold     : {r['hold']:+.2f}%   (same period, after warm-up)")
    print(f"Max drawdown     : {r['max_dd']:.2f}%")
    print(f"First / 2nd half : {r['half1']:+.2f}% / {r['half2']:+.2f}%   (both should be positive)")
    print(f"Time in market   : {100 * in_market / len(curve):.0f}%")
    print(f"Trades           : {r['trades']}   wins {len(wins)}   losses {len(losses)}")
    if r["trades"]:
        print(f"Win rate         : {100 * len(wins) / r['trades']:.1f}%")
        print(f"Profit factor    : {r['pf']:.2f}   (gross profit / gross loss; above 1 is profitable)")
        print(f"Avg win / loss   : {np.mean(wins) if wins else 0:+.2f} / {np.mean(losses) if losses else 0:+.2f}")
        print(f"Worst loss streak: {r['worst_streak']} in a row")
    print("--- risk guards ---")
    if halted_at:
        print(f"KILL SWITCH tripped on {fmt(halted_at)}: the bot stopped trading from then on.")
    else:
        print(f"Kill switch      : not tripped (limit {s.max_drawdown}%)")
    print(f"Entries skipped  : {acct.blocked['daily loss limit']} by daily loss limit, "
          f"{acct.blocked['losing streak']} by losing-streak pause")
    print("--- reading this ---")
    if acct.qty > 0:
        print("A position was still open at the end; it is valued at the last close.")
    if r["trades"] < 30:
        print("Fewer than 30 trades: too few to trust. Test more candles and other pairs.")
    if r["trades"] and (r["half1"] <= 0) != (r["half2"] <= 0):
        print("The two halves disagree: the result depends on the period, so treat it with caution.")
    print("Next: run the 'robust' command to see whether nearby settings agree.")
    print("=================================================\n")


def robust(df, s):
    """Backtest the chosen settings and 8 neighbours. A real edge survives small changes."""
    print("\n============== ROBUSTNESS CHECK ==============")
    print("Same data, 9 nearby settings. You want most of them profitable and similar.\n")
    rets = []
    if s.strategy == "line":
        print(f"{'average':>10} {'return':>10} {'max DD':>8} {'trades':>7} {'1st half':>9} {'2nd half':>9}")
        for k in (0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25, 1.375, 1.5):
            v = replace(s, line_period=max(5, round(s.line_period * k)))
            acct, curve, d, _, _ = backtest(df, v)
            r = stats(acct, curve, d, v)
            rets.append(r["ret"])
            print(f"{v.line_period:>10} {r['ret']:>+9.2f}% {r['max_dd']:>7.2f}% "
                  f"{r['trades']:>7} {r['half1']:>+8.2f}% {r['half2']:>+8.2f}%{'  <- yours' if k == 1.0 else ''}")
    elif s.strategy == "breakout":
        print(f"{'enter/exit':>10} {'return':>10} {'max DD':>8} {'trades':>7} {'1st half':>9} {'2nd half':>9}")
        variants = [(replace(s, breakout_enter=max(3, round(s.breakout_enter * k)),
                             breakout_exit=max(2, round(s.breakout_exit * k))), k == 1.0)
                    for k in (0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0)]
        for v, mine in variants:
            acct, curve, d, _, _ = backtest(df, v)
            r = stats(acct, curve, d, v)
            rets.append(r["ret"])
            print(f"{v.breakout_enter:>5}/{v.breakout_exit:<4} {r['ret']:>+9.2f}% {r['max_dd']:>7.2f}% "
                  f"{r['trades']:>7} {r['half1']:>+8.2f}% {r['half2']:>+8.2f}%{'  <- yours' if mine else ''}")
    else:
        print(f"{'fast/slow':>10} {'ATR x':>6} {'return':>9} {'max DD':>8} {'trades':>7} {'1st half':>9} {'2nd half':>9}")
        for scale in (0.75, 1.0, 1.25):
            for mult in (s.atr_mult - 0.5, s.atr_mult, s.atr_mult + 0.5):
                v = replace(s, ema_fast=max(2, round(s.ema_fast * scale)),
                            ema_slow=max(3, round(s.ema_slow * scale)), atr_mult=mult)
                acct, curve, d, _, _ = backtest(df, v)
                r = stats(acct, curve, d, v)
                rets.append(r["ret"])
                mark = "  <- yours" if scale == 1.0 and mult == s.atr_mult else ""
                print(f"{v.ema_fast:>4}/{v.ema_slow:<5} {mult:>6.1f} {r['ret']:>+8.2f}% {r['max_dd']:>7.2f}% "
                      f"{r['trades']:>7} {r['half1']:>+8.2f}% {r['half2']:>+8.2f}%{mark}")
    good = sum(1 for x in rets if x > 0)
    print(f"\nProfitable: {good} of 9.   Range: {min(rets):+.2f}% to {max(rets):+.2f}%")
    if good <= 4:
        print("Verdict: NOT robust. Most neighbours lose; your setting's result is likely luck.")
    elif good < 8 or max(rets) - min(rets) > 3 * abs(np.median(rets)) + 5:
        print("Verdict: MIXED. Results swing a lot with small changes; be cautious.")
    else:
        print("Verdict: consistent on this data. Still confirm on other coins and periods.")
    print("==============================================\n")


# -------------------------------------------------------------------- paper
def atomic_write(path, write):
    """Write to a temp file, then swap it in, so a crash never leaves a half-written file."""
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save(acct, state_file, trades_file, extra):
    atomic_write(state_file, lambda f: json.dump({**acct.state(), **extra}, f, indent=1))
    if acct.trades:                      # the log is rebuilt from the bot's memory, so they cannot disagree
        def w(f):
            wr = csv.DictWriter(f, fieldnames=list(acct.trades[0].keys()))
            wr.writeheader()
            wr.writerows(acct.trades)
        atomic_write(trades_file, w)


def say(msg):
    print(f"[{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC] {msg}", flush=True)


def paper(ex, symbol, timeframe, s, state_file, trades_file, reset_kill=False, poll=60):
    saved = {}
    if os.path.exists(state_file):
        with open(state_file) as f:
            saved = json.load(f)
        say(f"Resuming from {state_file}")
    extra = {"last_ts": saved.pop("last_ts", 0), "last_ok": saved.pop("last_ok", 0),
             "heartbeat": 0, "last_error": "", "last_price": saved.pop("last_price", 0),
             "strategy": s.strategy, "timeframe": timeframe}
    hard_stop = not closes_only(s)                 # breakout and line exit on closes only
    for k in ("heartbeat", "last_error", "strategy", "timeframe"):
        saved.pop(k, None)
    acct = Account(s, saved or None)
    if reset_kill and acct.halted:
        acct.halted, acct.peak = False, acct.cash
        say("Kill switch reset. Drawdown is now measured from the current balance.")
    tf_ms = ex.parse_timeframe(timeframe) * 1000
    say(f"PAPER trading {symbol} {timeframe} with simulated money. Balance {acct.cash:,.2f}. Ctrl+C to stop.")

    def sold(tr):
        say(f"SELL ({tr['reason']}) at {tr['exit']:.2f}  P/L {tr['pnl']:+.2f} ({tr['pnl_pct']:+.2f}%)")
        if acct.pause_until > tr["exit_ts"]:
            say(f"Losing streak: no new trades until {fmt(acct.pause_until)} UTC.")

    while True:
        try:
            if acct.halted and acct.qty == 0:
                save(acct, state_file, trades_file, {**extra, "heartbeat": time.time()})
                say("KILL SWITCH is on: max drawdown was reached, so the bot will not trade. "
                    "Review what happened, then restart with --reset-kill if you choose to continue.")
                return
            raw = ex.fetch_ohlcv(symbol, timeframe, limit=max(500, s.ema_trend * 2 + 50))
            df = add_indicators(to_frame(raw), s)
            closed = df.iloc[:-1]                      # the last row is still forming
            price = float(df["close"].iloc[-1])
            now = int(time.time() * 1000)
            new = closed[closed["ts"] > extra["last_ts"]] if extra["last_ts"] else closed.tail(1)

            # A) every finished candle not yet processed, oldest first (catches up after downtime)
            if len(new) > 1:
                say(f"Catching up on {len(new)} candles missed while offline.")
            for k in new.itertuples():
                if hard_stop and acct.qty > 0 and k.low <= acct.stop:
                    sold(acct.sell(min(acct.stop, k.open), k.ts + tf_ms - 1, "stop"))
                if acct.qty > 0:
                    acct.trail(k.close, k.atr, k.exit_level)
                if not k.ok:
                    acct.last_exit_high = 0.0
                if acct.update_guards(k.ts, acct.equity(k.close)):
                    say(f"KILL SWITCH: account is {s.max_drawdown}% below its peak.")
                extra["last_ts"] = int(k.ts)

            # B) every poll, at the live price: stop and kill switch
            if hard_stop and acct.qty > 0 and price <= acct.stop:
                sold(acct.sell(price, now, "stop"))
            floor = acct.kill_floor()
            if not acct.halted and floor is not None and acct.equity(price) <= floor:
                acct.halted = True
                say(f"KILL SWITCH: account is {s.max_drawdown}% below its peak.")
            if acct.qty > 0 and acct.halted:
                sold(acct.sell(price, now, "kill switch"))

            # C) once per new candle: act on the latest closed candle's signals
            if len(new):
                k = new.iloc[-1]
                if acct.qty > 0 and k["exit"]:
                    sold(acct.sell(price, now, "trend ended"))
                elif acct.qty == 0 and (k["enter"] or acct.wants_reentry(k["ok"], k["close"])):
                    why = acct.entry_block(now, acct.cash)
                    if why:
                        say(f"Entry signal skipped: {why}.")
                        if why in acct.blocked:
                            acct.blocked[why] += 1
                    elif acct.buy(price, float(k["atr"]), now, float(k["exit_level"])):
                        say(f"BUY {acct.qty:.6f} at {acct.entry:.2f}  "
                            f"{'stop' if hard_stop else 'exit level'} {acct.stop:.2f}")
                eq = acct.equity(price)
                pos = (f"in position, {'stop' if hard_stop else 'exit level'} {acct.stop:.2f}"
                       if acct.qty > 0 else "no position")
                say(f"price {price:.2f}  equity {eq:,.2f}  from peak {100 * (eq / acct.peak - 1):+.1f}%  "
                    f"ADX {k['adx']:.0f}  ATR {k['atr_pct']:.1f}%  {pos}")

            extra.update(last_ok=time.time(), heartbeat=time.time(), last_error="", last_price=price)
            save(acct, state_file, trades_file, extra)
        except KeyboardInterrupt:
            say("Stopped.")
            return
        except Exception as e:                    # exchange or internet trouble must not kill the bot
            say(f"Problem: {e}. Retrying.")
            extra.update(heartbeat=time.time(), last_error=str(e)[:200])
            try:
                save(acct, state_file, trades_file, extra)
            except Exception:
                pass
        try:
            time.sleep(poll)
        except KeyboardInterrupt:
            say("Stopped.")
            return


# ----------------------------------------------------------------- selftest
def selftest():
    s = Settings()
    df = synthetic()
    results = []

    def check(name, cond):
        results.append(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")

    print("\nSelf-test on made-up data (checks the bot's logic, not the strategy's profitability):\n")
    full, part = add_indicators(df, s), add_indicators(df.iloc[:3000], s)
    check("signals never use future prices",
          all((full[c].iloc[:3000].values == part[c].values).all() for c in ("enter", "exit", "ok")))

    acct, curve, _, _, _ = backtest(df, s)
    booked = acct.cash + (acct.entry_cost if acct.qty > 0 else 0)
    check("books balance: cash + open trade = start + all P/L",
          abs(s.start_cash + sum(t["pnl"] for t in acct.trades) - booked) < 0.05)
    check("cash never borrowed (no leverage)", acct.cash >= 0 and all(t["qty"] > 0 for t in acct.trades))
    check("entries always come after the previous exit",
          all(a["exit_ts"] <= b["entry_ts"] for a, b in zip(acct.trades, acct.trades[1:])))

    a = Account(s)
    a.buy(100.0, 2.0, 0)
    first = a.stop
    a.trail(110.0, 2.0)
    raised = a.stop
    a.trail(90.0, 5.0)
    check("stop moves up with price and never moves down", raised > first and a.stop == raised)

    a = Account(s)
    a.buy(100.0, 2.0, 0)
    t = a.sell(a.stop, 1, "stop")
    check("a stopped trade loses about the risk setting (1% of 1000)", -13.5 < t["pnl"] < -10.0)

    tight = replace(s, max_drawdown=2.0)
    k, kcurve, _, _, halted_at = backtest(df, tight)
    pk = np.maximum.accumulate(kcurve)
    check("kill switch trips, closes the position and blocks all later trades",
          k.halted and halted_at is not None and k.qty == 0
          and all(t["entry_ts"] <= halted_at for t in k.trades)
          and ((kcurve - pk) / pk).min() * 100 > -3.5)

    a = Account(s)
    a.update_guards(0, 1000.0)
    a.cash = 970.0
    blocked_today = a.entry_block(1000, 970.0)
    check("daily loss limit blocks today and clears at the next UTC day",
          blocked_today == "daily loss limit" and a.entry_block(DAY_MS + 1, 970.0) is None)

    a = Account(s)
    for i in range(3):
        a.buy(100.0, 2.0, i)
        a.sell(95.0, i, "stop")
    check("three losses in a row pause new trades for 24h",
          a.entry_block(10, a.cash) == "losing streak"
          and a.entry_block(10 + 25 * 3_600_000, a.cash) is None)

    a = Account(s)
    a.buy(100.0, 2.0, 5)
    b = Account(s, json.loads(json.dumps(a.state())))
    check("account survives save and restore unchanged", a.state() == b.state())

    # breakout strategy
    bs = replace(s, strategy="breakout", max_position=50.0, max_drawdown=0.0, daily_loss_limit=0.0, max_loss_streak=0)
    full, part = add_indicators(df, bs), add_indicators(df.iloc[:3000], bs)
    check("breakout: signals never use future prices",
          all((full[c].iloc[:3000].values == part[c].values).all() for c in ("enter", "exit")))
    acct, curve, _, _, _ = backtest(df, bs)
    booked = acct.cash + (acct.entry_cost if acct.qty > 0 else 0)
    check("breakout: books balance and trades happen",
          len(acct.trades) > 3 and abs(bs.start_cash + sum(t["pnl"] for t in acct.trades) - booked) < 0.05)
    check("breakout: exits only on closes, never an intraday stop",
          all(t["reason"] == "trend ended" for t in acct.trades))
    a = Account(bs)
    a.buy(100.0, 2.0, 0, 90.0)
    check("breakout: invests the set share of the account (50%)", abs(a.entry_cost - 500.0) < 0.01 and a.stop == 90.0)
    a = Account(bs)
    check("breakout: refuses to buy without a valid exit level below the price",
          not a.buy(100.0, 2.0, 0, 120.0) and not a.buy(100.0, 2.0, 0, float("nan")) and a.cash == 1000.0)

    # line (long-average) strategy
    ls = replace(s, strategy="line", max_position=100.0, max_drawdown=0.0, daily_loss_limit=0.0, max_loss_streak=0)
    full, part = add_indicators(df, ls), add_indicators(df.iloc[:3000], ls)
    check("line: signals never use future prices",
          all((full[c].iloc[:3000].values == part[c].values).all() for c in ("enter", "exit")))
    acct, curve, _, _, _ = backtest(df, ls)
    booked = acct.cash + (acct.entry_cost if acct.qty > 0 else 0)
    check("line: books balance, trades happen, exits only on closes",
          len(acct.trades) > 3 and abs(ls.start_cash + sum(t["pnl"] for t in acct.trades) - booked) < 0.05
          and all(t["reason"] == "trend ended" for t in acct.trades))

    print(f"\n{sum(results)} of {len(results)} checks passed.\n")
    return all(results)


# --------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description="Crypto bot: backtest and paper trading only (no real orders).")
    p.add_argument("mode", choices=["backtest", "robust", "paper", "settings", "selftest", "probe"])
    p.add_argument("--exchange", default="binance",
                   help="price data source: binance, bybit, kucoin, okx ... or yahoo for stocks and funds")
    p.add_argument("--symbol", default="BTC/USDT")
    p.add_argument("--timeframe", default="1h")
    p.add_argument("--candles", type=int, default=8000, help="backtest length")
    p.add_argument("--csv", help="backtest from a CSV file (open,high,low,close) instead of downloading")
    p.add_argument("--poll", type=int, default=60, help="paper mode: seconds between price checks")
    p.add_argument("--reset-kill", action="store_true", help="paper mode: clear a tripped kill switch")
    g = p.add_argument_group("strategy, money and risk settings")
    for f in fields(Settings):
        g.add_argument("--" + f.name.replace("_", "-"), type=f.type, default=f.default,
                       help=f"{HELP[f.name]} (default {f.default})")
    a = p.parse_args()
    s = Settings(**{f.name: getattr(a, f.name) for f in fields(Settings)})

    if a.mode == "selftest":
        sys.exit(0 if selftest() else 1)
    if a.mode == "probe":                       # can this server get prices from this source?
        try:
            rows = make_exchange(a.exchange).fetch_ohlcv(a.symbol, a.timeframe, limit=5)
            sys.exit(0 if rows else 1)
        except Exception as e:
            sys.exit(f"{a.exchange}: {' '.join(str(e).split())[:160]}")
    if a.mode == "settings":
        print("\nCurrent settings (change any with --name value):\n")
        for f in fields(Settings):
            print(f"  --{f.name.replace('_', '-'):<20} {getattr(s, f.name):<8} {HELP[f.name].replace('%%', '%')}")
        print()
    elif a.mode in ("backtest", "robust"):
        if a.csv:
            df = load_csv(a.csv)
        else:
            print(f"Downloading {a.candles} x {a.timeframe} candles of {a.symbol} from {a.exchange} ...")
            try:
                df = fetch_history(make_exchange(a.exchange), a.symbol, a.timeframe, a.candles)
            except Exception as e:
                sys.exit(f"Could not get market data from {a.exchange}: {' '.join(str(e).split())[:200]}")
        if len(df) < warmup(s) * 2:
            sys.exit(f"Only {len(df)} candles; need at least {warmup(s) * 2}.")
        if a.mode == "robust":
            robust(df, s)
            return
        acct, curve, df, in_market, halted_at = backtest(df, s)
        report(acct, curve, df, s, in_market, halted_at)
        if acct.trades:
            pd.DataFrame(acct.trades).to_csv("backtest_trades.csv", index=False)
            print("Every trade saved to backtest_trades.csv")
    else:
        tag = a.symbol.replace("/", "") + "_" + a.timeframe
        paper(make_exchange(a.exchange), a.symbol, a.timeframe, s,
              f"paper_state_{tag}.json", f"paper_trades_{tag}.csv", a.reset_kill, a.poll)


if __name__ == "__main__":
    main()
