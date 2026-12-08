#!/usr/bin/env python3
"""
Watchdog v2: supervises crypto_bot.py in paper mode around the clock.

Run this INSTEAD of running the bot directly (both files in the same folder):

    python watchdog.py --symbol BTC/USDT --timeframe 1h

Any extra flags are passed on to the bot, e.g. --risk-per-trade 0.5

What it does
  - Restarts the bot if it crashes or freezes (gives up after too many in an hour).
  - Tells you when the exchange or internet is unreachable, and when it is back.
    (The bot keeps retrying by itself; it is not restarted for this.)
  - Audits the account after every update:
      * balance is never negative, position is never negative
      * an open position always has a stop, and the stop is below the high
      * cash + money in the open trade = starting cash + sum of all trade P/L
      * the trade log file has the same number of trades as the bot's memory
  - Checks each trade's prices against the exchange's own candles.
  - If the audit fails twice in a row, it STOPS the bot and alerts you.
    A bot with wrong books must not keep trading.
  - After any deliberate stop (failed audit, kill switch, too many restarts) it
    refuses to start again, even after a reboot, until you pass --clear-stop.
  - Reports every trade and every guard that trips.
  - Sends a daily "still alive" summary, so silence from the watchdog itself
    tells you the computer or server is down.

PHONE ALERTS (Telegram)
  Create a bot with @BotFather, then set before starting:
      export TELEGRAM_TOKEN=...
      export TELEGRAM_CHAT_ID=...

START AUTOMATICALLY AFTER A REBOOT (Linux VPS, systemd)
  Save as /etc/systemd/system/cryptobot.service, changing the paths and user:

      [Unit]
      Description=Crypto paper bot watchdog
      After=network-online.target
      Wants=network-online.target

      [Service]
      User=YOUR_USER
      WorkingDirectory=/home/YOUR_USER/bot
      Environment=TELEGRAM_TOKEN=... TELEGRAM_CHAT_ID=...
      ExecStart=/usr/bin/python3 /home/YOUR_USER/bot/watchdog.py --symbol BTC/USDT --timeframe 1h
      Restart=always
      RestartSec=30

      [Install]
      WantedBy=multi-user.target

  Then:  sudo systemctl enable --now cryptobot
  Systemd also restarts the watchdog itself if it ever dies.

A watchdog catches crashes, outages and bookkeeping errors. It cannot judge
whether a trade was a good idea, and it cannot prevent market losses.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))


def alert(msg, phone=True):
    line = f"[{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC] {msg}"
    print(line, flush=True)
    with open("watchdog.log", "a") as f:
        f.write(line + "\n")
    token, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if phone and token and chat:
        try:
            data = urllib.parse.urlencode({"chat_id": chat, "text": "Bot watchdog: " + msg}).encode()
            urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", data, timeout=15)
        except Exception as e:
            print(f"  (could not send Telegram alert: {e})", flush=True)


STOP_FILE = "watchdog_stopped.txt"


def halt(reason, code):
    """Deliberate stop: leave a marker so nothing restarts the bot until a person clears it."""
    with open(STOP_FILE, "w") as f:
        f.write(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC  {reason}\n")
    sys.exit(code)


def tf_seconds(tf):
    return int(tf[:-1]) * {"m": 60, "h": 3600, "d": 86400, "w": 604800}[tf[-1]]


def audit(state, trades_file):
    """Return a list of problems found in the bot's books (empty = all good)."""
    bad = []
    cash, qty = state["cash"], state["qty"]
    if cash < -0.01:
        bad.append(f"cash is negative ({cash:.2f})")
    if qty < 0:
        bad.append(f"position size is negative ({qty})")
    if qty > 0:
        if state["stop"] <= 0:
            bad.append("open position has no stop")
        elif state["stop"] >= state["high"]:
            bad.append(f"stop {state['stop']:.2f} is not below the high {state['high']:.2f}")
        if state["entry_cost"] <= 0:
            bad.append("open position has no recorded cost")
    elif state["entry_cost"] != 0 or state["stop"] != 0:
        bad.append("no position, but entry cost or stop is still set")
    trades = state["trades"]
    expected = state["start_cash"] + sum(t["pnl"] for t in trades)
    actual = cash + (state["entry_cost"] if qty > 0 else 0)
    if abs(expected - actual) > 0.01 + 0.0001 * len(trades):
        bad.append(f"books do not balance: expected {expected:.2f}, found {actual:.2f}")
    if os.path.exists(trades_file):
        with open(trades_file) as f:
            rows = max(0, sum(1 for _ in csv.reader(f)) - 1)
        if rows != len(trades):
            bad.append(f"trade log has {rows} trades but the bot remembers {len(trades)}")
    elif trades:
        bad.append("trades were made but the trade log file is missing")
    return bad


def read_state(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


class PriceChecker:
    """Compares a trade's entry and exit prices with the exchange's own candles."""

    def __init__(self, exchange, symbol, timeframe):
        self.symbol, self.tf, self.tf_ms = symbol, timeframe, tf_seconds(timeframe) * 1000
        self.ex = None
        try:
            import ccxt
            self.ex = getattr(ccxt, exchange)({"enableRateLimit": True})
        except Exception as e:
            alert(f"Independent price check is off ({e}).", phone=False)

    def problems(self, trade):
        if not self.ex:
            return []
        bad = []
        for side in ("entry", "exit"):
            ts, px = trade[side + "_ts"], trade[side]
            try:
                c = self.ex.fetch_ohlcv(self.symbol, self.tf, since=ts - 2 * self.tf_ms, limit=4)
            except Exception:
                return []                         # exchange unreachable; that is reported elsewhere
            if not c:
                continue
            lo, hi = min(x[3] for x in c) * 0.99, max(x[2] for x in c) * 1.01
            if not lo <= px <= hi:
                bad.append(f"{side} price {px:.2f} is outside the market range {lo:.2f}-{hi:.2f} at that time")
        return bad


def summary(state):
    price = state.get("last_price") or 0
    eq = state["cash"] + state["qty"] * price
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    done = [t for t in state["trades"] if t["exit_time"].startswith(today)]
    pos = f"in a trade, stop {state['stop']:.2f}" if state["qty"] > 0 else "no open trade"
    return (f"Daily report: still running. Equity {eq:,.2f} ({100 * (eq / state['start_cash'] - 1):+.1f}% since start, "
            f"{100 * (eq / state['peak'] - 1):+.1f}% from peak). {len(state['trades'])} trades so far, "
            f"{len(done)} closed today ({sum(t['pnl'] for t in done):+.2f}). Now: {pos}.")


def main():
    p = argparse.ArgumentParser(description="Supervise crypto_bot.py paper trading 24/7.")
    p.add_argument("--symbol", default="BTC/USDT")
    p.add_argument("--timeframe", default="1h")
    p.add_argument("--exchange", default="binance")
    p.add_argument("--bot", default=os.path.join(HERE, "crypto_bot.py"), help="path to the bot script")
    p.add_argument("--check-every", type=int, default=60, help="seconds between checks")
    p.add_argument("--frozen-after", type=int, default=600, help="seconds without a heartbeat before a restart")
    p.add_argument("--outage-after", type=int, default=300, help="seconds of exchange errors before an alert")
    p.add_argument("--max-restarts", type=int, default=5, help="restarts per hour before giving up")
    p.add_argument("--report-hour", type=int, default=6, help="UTC hour of the daily report (6 = 08:00 in South Africa)")
    p.add_argument("--clear-stop", action="store_true", help="start again after a deliberate stop")
    p.add_argument("--no-price-check", action="store_true", help="skip the independent price check")
    a, extra = p.parse_known_args()

    if os.path.exists(STOP_FILE):
        if not a.clear_stop:
            with open(STOP_FILE) as f:
                why = f.read().strip()
            alert(f"NOT STARTING: the watchdog stopped the bot earlier ({why}). "
                  "Review what happened, then start with --clear-stop.", phone=False)
            sys.exit(3)
        os.remove(STOP_FILE)

    tag = a.symbol.replace("/", "") + "_" + a.timeframe
    state_file, trades_file = f"paper_state_{tag}.json", f"paper_trades_{tag}.csv"
    base = [sys.executable, a.bot, "paper", "--symbol", a.symbol, "--timeframe", a.timeframe,
            "--exchange", a.exchange]
    first_extra = list(extra)
    extra = [x for x in extra if x != "--reset-kill"]      # a reset applies to the first start only
    checker = None if a.no_price_check else PriceChecker(a.exchange, a.symbol, a.timeframe)

    restarts = []
    box = {"proc": None, "started": 0.0}

    def start(why, args):
        now = time.time()
        restarts[:] = [t for t in restarts if now - t < 3600] + [now]
        if len(restarts) > a.max_restarts + 1:
            alert(f"GIVING UP: the bot needed more than {a.max_restarts} restarts in an hour. "
                  "It is stopped. Check bot.log.")
            halt("too many restarts", 1)
        with open("bot.log", "a") as log:
            box["proc"] = subprocess.Popen(base + args, stdout=log, stderr=subprocess.STDOUT)
        box["started"] = now
        alert(f"Bot started ({why}).", phone=why != "first start")

    def stop():
        proc = box["proc"]
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                proc.kill()

    seen_trades, seen_halt, seen_beat = None, False, 0
    exchange_down, failed_once, last_report_day = False, False, None
    alert(f"Watchdog on duty for {a.symbol} {a.timeframe}. Bot output goes to bot.log.", phone=False)
    start("first start", first_extra)
    try:
        while True:
            time.sleep(a.check_every)
            now = time.time()
            state = read_state(state_file)

            if state and state.get("heartbeat", 0) != seen_beat:
                seen_beat = state["heartbeat"]

                # 1) audit the books (a second look before acting, in case a save was in progress)
                problems = audit(state, trades_file)
                if problems and not failed_once:
                    failed_once = True
                    time.sleep(3)
                    state = read_state(state_file) or state
                    problems = audit(state, trades_file)
                if problems:
                    stop()
                    alert("AUDIT FAILED, bot stopped: " + "; ".join(problems))
                    halt("audit failed: " + "; ".join(problems), 2)
                failed_once = False

                # 2) report new trades and check their prices against the market
                n = len(state["trades"])
                if seen_trades is not None and n > seen_trades:
                    for t in state["trades"][seen_trades:]:
                        alert(f"Trade closed ({t['reason']}): P/L {t['pnl']:+.2f} ({t['pnl_pct']:+.2f}%). "
                              f"Cash now {state['cash']:,.2f}.")
                        for bad in (checker.problems(t) if checker else []):
                            alert("PRICE CHECK WARNING: " + bad)
                seen_trades = n
                if state["halted"] and not seen_halt:
                    alert("KILL SWITCH tripped: max drawdown reached. The bot has stopped trading.")
                seen_halt = state["halted"]

                # 3) exchange or internet trouble (the bot is alive and retrying)
                down = bool(state.get("last_error")) and now - (state.get("last_ok") or box["started"]) > a.outage_after
                if down and not exchange_down:
                    risk = " A trade is open and cannot be protected until prices return." if state["qty"] > 0 else ""
                    alert(f"Exchange unreachable for over {a.outage_after // 60} minutes: "
                          f"{' '.join(state['last_error'].split())[:120]}.{risk}")
                elif exchange_down and not state.get("last_error"):
                    alert("Exchange is reachable again. Bot is catching up on what it missed.")
                exchange_down = down if state.get("last_error") else False

                # 4) daily "still alive" report
                utc = datetime.now(timezone.utc)
                if utc.hour == a.report_hour and last_report_day != utc.date():
                    last_report_day = utc.date()
                    alert(summary(state))

            # 5) is the bot process still running?
            code = box["proc"].poll()
            if code is not None:
                if state and state["halted"] and state["qty"] == 0:
                    alert("Bot exited because the kill switch is on. Watchdog standing down. "
                          "Review, then restart with --clear-stop --reset-kill if you choose to continue.")
                    halt("kill switch tripped", 0)
                alert(f"Bot stopped unexpectedly (exit code {code}).")
                start("restart after crash", extra)
                continue

            # 6) is the bot running but frozen?
            last = max(state.get("heartbeat", 0) if state else 0, box["started"])
            if now - last > a.frozen_after:
                alert(f"Bot has been frozen for {int((now - last) / 60)} minutes. Restarting it.")
                stop()
                start("restart after freeze", extra)
    except KeyboardInterrupt:
        stop()
        alert("Watchdog and bot stopped by you.", phone=False)


if __name__ == "__main__":
    main()
