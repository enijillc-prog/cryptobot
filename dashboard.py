#!/usr/bin/env python3
"""
Read-only dashboard for the paper-trading bot.

Shows balance, the open trade, risk guards, trade history and the watchdog log
on one phone-friendly page. It only reads the bot's files; it cannot trade or
change anything.

    DASH_PASSWORD=your-long-password python dashboard.py --data /data --port 8787

Log in with user "bot" and that password. It refuses to start without a
password of at least 12 characters.
"""
import argparse
import base64
import glob
import hmac
import html
import json
import os
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

USER = "bot"
PASSWORD = os.environ.get("DASH_PASSWORD", "")
DATA = "/data"

CSS = """
:root{--bg:#f4f5f7;--card:#fff;--ink:#16202b;--mute:#667085;--line:#e4e7ec;--good:#0a7d4f;--bad:#b42318;--warn:#b54708;--accent:#1d4ed8}
@media(prefers-color-scheme:dark){:root{--bg:#0e1116;--card:#171b22;--ink:#e6e9ee;--mute:#98a2b3;--line:#2a303a;--good:#3ecf8e;--bad:#f97066;--warn:#fdb022;--accent:#7aa2ff}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:760px;margin:0 auto;padding:16px}
h1{font-size:20px;margin:4px 0 2px}
hr{border:0;border-top:2px solid var(--line);margin:22px 0 16px}
.sub{color:var(--mute);font-size:13px;margin-bottom:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px;margin-bottom:12px}
.card h2{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--mute);margin:0 0 10px;font-weight:600}
.banner{border-left:5px solid var(--good);font-weight:600}
.banner.bad{border-left-color:var(--bad)}.banner.warn{border-left-color:var(--warn)}
.banner small{display:block;font-weight:400;color:var(--mute);margin-top:4px}
.big{font-size:34px;font-weight:700;font-variant-numeric:tabular-nums;line-height:1.1}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px 16px;margin-top:12px}
.k{color:var(--mute);font-size:12px}.v{font-weight:600;font-variant-numeric:tabular-nums}
.good{color:var(--good)}.bad{color:var(--bad)}.warn{color:var(--warn)}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:7px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{color:var(--mute);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.04em}
pre{margin:0;font:12px/1.5 ui-monospace,Menlo,Consolas,monospace;white-space:pre-wrap;word-break:break-word;color:var(--mute)}
svg{width:100%;height:70px;display:block;margin-top:10px}
footer{color:var(--mute);font-size:12px;text-align:center;padding:8px 0 24px}
"""


def esc(x):
    return html.escape(str(x), quote=True)


def money(x):
    return f"{x:,.2f}"


def pct(x):
    return f"{x:+.2f}%"


def tone(x):
    return "good" if x > 0 else "bad" if x < 0 else ""


def ago(seconds):
    seconds = int(max(0, seconds))
    if seconds < 90:
        return f"{seconds} s ago"
    if seconds < 5400:
        return f"{seconds // 60} min ago"
    if seconds < 172800:
        return f"{seconds // 3600} h ago"
    return f"{seconds // 86400} days ago"


def tail(path, n):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 20000))
            return f.read().decode("utf-8", "replace").splitlines()[-n:]
    except OSError:
        return []


def bots():
    """One entry per bot: the data folder itself, then each sub-folder that holds an account file."""
    found = []
    for folder in [DATA] + sorted(glob.glob(os.path.join(DATA, "*", ""))):
        files = sorted(glob.glob(os.path.join(folder, "paper_state_*.json")), key=os.path.getmtime, reverse=True)
        if files:
            found.append((folder, files[0]))
    return found


def load(path):
    try:
        with open(path) as f:
            return json.load(f), os.path.basename(path)[len("paper_state_"):-len(".json")]
    except (OSError, ValueError):
        return None, ""


def sparkline(values):
    if len(values) < 2:
        return ""
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1
    pts = " ".join(f"{i * 300 / (len(values) - 1):.1f},{62 - (v - lo) * 54 / span:.1f}" for i, v in enumerate(values))
    colour = "var(--good)" if values[-1] >= values[0] else "var(--bad)"
    return (f'<svg viewBox="0 0 300 70" preserveAspectRatio="none" role="img" aria-label="Balance after each closed trade">'
            f'<polyline fill="none" stroke="{colour}" stroke-width="2" vector-effect="non-scaling-stroke" points="{pts}"/></svg>')


def cell(label, value, cls=""):
    return f'<div><div class="k">{esc(label)}</div><div class="v {cls}">{value}</div></div>'


STRATEGY_NAMES = {"breakout": "55-day breakout", "line": "200-day average rule", "trend": "hourly trend"}


def render_bot(out, folder, path, now):
    s, name = load(path)
    stop_note = ""
    try:
        with open(os.path.join(folder, "watchdog_stopped.txt")) as f:
            stop_note = f.read().strip()
    except OSError:
        pass
    if s is None:
        out.append('<div class="card banner warn">Waiting for the bot<small>Its account file could not be read yet.</small></div>')
        return
    closes = s.get("strategy") in ("breakout", "line")
    market = name.rsplit("_", 1)[0]
    out.append(f'<h1>{esc(market)}</h1><div class="sub">{esc(STRATEGY_NAMES.get(s.get("strategy"), s.get("strategy", "")))}'
               f' &middot; {esc(s.get("timeframe", ""))} candles &middot; simulated money</div>')
    beat = now - s.get("heartbeat", 0)
    price = s.get("last_price") or 0
    eq = s["cash"] + s["qty"] * price
    if stop_note:
        out.append(f'<div class="card banner bad">Stopped by the watchdog<small>{esc(stop_note)}</small></div>')
    elif s.get("halted"):
        out.append('<div class="card banner bad">Kill switch is on<small>Maximum drawdown was reached. '
                   'The bot is not trading.</small></div>')
    elif beat > 3600:
        out.append(f'<div class="card banner bad">Bot is not responding<small>Last sign of life {ago(beat)}.</small></div>')
    elif s.get("last_error"):
        out.append(f'<div class="card banner warn">Price source unreachable<small>{esc(" ".join(s["last_error"].split())[:160])}. '
                   f'Last good price {ago(now - s.get("last_ok", 0)) if s.get("last_ok") else "never"}.</small></div>')
    else:
        doing = "In a trade" if s["qty"] > 0 else "Watching for an entry"
        out.append(f'<div class="card banner">Running &middot; {doing}<small>Last check {ago(beat)}.</small></div>')

    start = s.get("start_cash", 1000.0)
    total = 100 * (eq / start - 1)
    peak = 100 * (eq / s["peak"] - 1) if s.get("peak") else 0
    trades = s.get("trades", [])
    wins = [t for t in trades if t["pnl"] > 0]
    balances = [start]
    for t in trades:
        balances.append(balances[-1] + t["pnl"])
    out.append('<div class="card"><h2>Account</h2>'
               f'<div class="big">{money(eq)}</div><div class="k">started with {money(start)}</div>'
               '<div class="grid">'
               + cell("Since start", pct(total), tone(total))
               + cell("From peak", pct(peak), tone(peak))
               + cell("Closed trades", f"{len(trades)}")
               + cell("Win rate", f"{100 * len(wins) / len(trades):.0f}%" if trades else "&ndash;")
               + "</div>" + sparkline(balances) + "</div>")

    if s["qty"] > 0:
        unreal = s["qty"] * price * (1 - 0.001) - s["entry_cost"]
        at_stop = s["qty"] * s["stop"] - s["entry_cost"]
        out.append('<div class="card"><h2>Open trade</h2><div class="grid">'
                   + cell("Bought at", money(s["entry"]))
                   + cell("Price now", money(price))
                   + cell("Exit level (sells after a close below)" if closes else "Stop (sells below)", money(s["stop"]))
                   + cell("Size", f'{s["qty"]:.6f}')
                   + cell("Profit / loss now", money(unreal), tone(unreal))
                   + cell("If it sells at that level", money(at_stop), tone(at_stop))
                   + "</div></div>")
    else:
        out.append(f'<div class="card"><h2>Open trade</h2>None. Price now {money(price)}.</div>')

    paused = s.get("pause_until", 0) / 1000 > now
    out.append('<div class="card"><h2>Risk guards</h2><div class="grid">'
               + cell("Kill switch", "TRIPPED" if s.get("halted") else "Armed", "bad" if s.get("halted") else "good")
               + cell("Losing-streak pause",
                      f'until {datetime.fromtimestamp(s["pause_until"] / 1000, timezone.utc):%d %b %H:%M} UTC' if paused else "Off",
                      "warn" if paused else "")
               + "</div></div>")

    out.append('<div class="card"><h2>Trade history</h2>')
    if trades:
        out.append('<div class="scroll"><table><tr><th>Closed (UTC)</th><th>Entry</th><th>Exit</th>'
                   '<th>P/L</th><th>%</th><th>Why</th></tr>')
        for t in reversed(trades[-50:]):
            c = tone(t["pnl"])
            out.append(f'<tr><td>{esc(t["exit_time"])}</td><td>{money(t["entry"])}</td><td>{money(t["exit"])}</td>'
                       f'<td class="{c}">{t["pnl"]:+.2f}</td><td class="{c}">{t["pnl_pct"]:+.2f}</td>'
                       f'<td>{esc(t["reason"])}</td></tr>')
        out.append("</table></div>")
    else:
        out.append({"breakout": "No closed trades yet. This strategy buys only when the price closes above its highest "
                                "level in 55 days, so it can wait for weeks.",
                    "line": "No closed trades yet. This strategy holds while the price is above its 200-day average "
                            "and sells after a close below it, so trades are months apart."}.get(
                        s.get("strategy"), "No closed trades yet."))
    out.append("</div>")

    log = tail(os.path.join(folder, "watchdog.log"), 12)
    out.append('<div class="card"><h2>Watchdog log</h2><pre>'
               + (esc("\n".join(reversed(log))) if log else "Nothing logged yet.") + "</pre></div>")
    last = [l for l in tail(os.path.join(folder, "bot.log"), 40) if "price " in l][-1:]
    if last:
        out.append(f'<div class="card"><h2>Latest reading</h2><pre>{esc(last[0])}</pre></div>')


def page():
    now = time.time()
    out = ['<!doctype html><html lang="en"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width,initial-scale=1">',
           '<meta http-equiv="refresh" content="60"><meta name="robots" content="noindex">',
           f"<title>Paper bots</title><style>{CSS}</style></head><body><main>"]
    out.append(f'<div class="sub">Paper trading &middot; {datetime.now(timezone.utc):%d %b %Y %H:%M} UTC</div>')
    found = bots()
    if not found:
        out.append('<div class="card banner warn">Waiting for the bots<small>No account file yet. '
                   'One appears after a bot receives its first prices.</small></div>')
    for i, (folder, path) in enumerate(found):
        if i:
            out.append('<hr>')
        render_bot(out, folder, path, now)
    out.append("<footer>Read-only. Simulated money, no real orders. Refreshes every minute.</footer></main></body></html>")
    return "".join(out).encode()


class Handler(BaseHTTPRequestHandler):
    server_version = "dash"
    sys_version = ""

    def log_message(self, *a):
        pass

    def authorised(self):
        head = self.headers.get("Authorization", "")
        if not head.startswith("Basic "):
            return False
        try:
            user, _, pw = base64.b64decode(head[6:]).decode("utf-8", "replace").partition(":")
        except ValueError:
            return False
        ok = hmac.compare_digest(user.encode(), USER.encode()) & hmac.compare_digest(pw.encode(), PASSWORD.encode())
        if not ok:
            time.sleep(2)                     # slows down password guessing
        return ok

    def do_GET(self):
        if not self.authorised():
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="Paper bot", charset="UTF-8"')
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path.split("?")[0] != "/":
            self.send_error(404)
            return
        try:
            body = page()
        except Exception as e:                # never show a stack trace to the browser
            body = f"<p>Dashboard error: {esc(type(e).__name__)}</p>".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)


def main():
    global DATA
    p = argparse.ArgumentParser(description="Read-only dashboard for the paper-trading bot.")
    p.add_argument("--data", default="/data", help="folder holding the bot's files")
    p.add_argument("--port", type=int, default=8787)
    a = p.parse_args()
    DATA = a.data
    if len(PASSWORD) < 12:
        raise SystemExit("Set DASH_PASSWORD to a password of at least 12 characters. Not starting.")
    print(f"Dashboard listening on port {a.port} (user: {USER})", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
