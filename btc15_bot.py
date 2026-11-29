#!/usr/bin/env python3
"""
btc15_bot.py - BTC 15-minute Up/Down bot (PAPER TRADING ONLY).

How it works
  1. Streams live BTC price (Coinbase or Binance websocket).
  2. Each 15-minute round (aligned to UTC :00 :15 :30 :45) it captures the open price.
  3. Estimates P(close >= open) from the gap, time left and live volatility:
         P(up) = Phi( ln(price/ref) / (sigma_per_sec * sqrt(seconds_left)) )
  4. Reads the real Polymarket order book for the side it likes, walks the asks
     for your stake size, subtracts fees, and enters only if
         P(win) - avg_fill_price - fee_per_share >= --min-edge
  5. Holds to settlement, logs every trade to CSV, tracks P&L and calibration.

Usage
  pip install websockets
  python btc15_bot.py selftest      # offline tests, no network needed
  python btc15_bot.py paper         # live data, fake money

No real orders are ever placed. Prove a positive edge in paper mode first.
"""
import argparse
import asyncio
import csv
import json
import math
import os
import sys
import tempfile
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

ROUND = 900  # seconds
GAMMA_URL = "https://gamma-api.polymarket.com/markets"
CLOB_BOOK_URL = "https://clob.polymarket.com/book"

CSV_FIELDS = [
    "time_utc", "round_start", "elapsed_s", "side", "p_win", "sigma_sec",
    "gap_pct", "avg_price", "shares", "stake", "fee", "edge",
    "result", "pnl",
]


def log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ", time.gmtime()) + msg, flush=True)


# --------------------------------------------------------------------------
# Pure math
# --------------------------------------------------------------------------
def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def prob_up(price: float, ref: float, sigma_sec: float, secs_left: float,
            vol_mult: float = 1.0) -> float:
    """Probability the round closes at or above ref (zero-drift model)."""
    if secs_left <= 0:
        return 1.0 if price >= ref else 0.0
    s = max(sigma_sec, 1e-9) * vol_mult * math.sqrt(secs_left)
    return norm_cdf(math.log(price / ref) / s)


def fee_per_share(price: float, fee_rate: float) -> float:
    """Taker fee per share. Modeled as rate * price * (price*(1-price))^2.
    VERIFY against Polymarket's current fee schedule and adjust --fee-rate."""
    return fee_rate * price * (price * (1.0 - price)) ** 2


def fill(asks: List[Tuple[float, float]], stake: float) -> Optional[Tuple[float, float]]:
    """Walk asks (price, size) ascending to spend `stake` dollars.
    Returns (avg_price, shares) or None if the book is too thin."""
    spent = 0.0
    shares = 0.0
    for price, size in sorted(asks):
        if price <= 0 or size <= 0:
            continue
        dollars = min(stake - spent, price * size)
        shares += dollars / price
        spent += dollars
        if spent >= stake - 1e-9:
            break
    if spent < stake - 1e-6 or shares <= 0:
        return None
    return stake / shares, shares


def decide(p: float, asks: List[Tuple[float, float]], stake: float,
           fee_rate: float, min_edge: float, max_price: float) -> Optional[dict]:
    f = fill(asks, stake)
    if f is None:
        return None
    avg, shares = f
    if avg > max_price:
        return None
    fee = fee_per_share(avg, fee_rate) * shares
    edge = p - avg - fee / shares
    if edge < min_edge:
        return None
    return {"avg": avg, "shares": shares, "fee": fee, "edge": edge}


def settle_pnl(stake: float, shares: float, fee: float, win: bool) -> float:
    return (shares if win else 0.0) - stake - fee


def vote_from(x: float, thr: float) -> Optional[str]:
    return "UP" if x > thr else ("DOWN" if x < -thr else None)


def _past_price(hist, cur_sec: int, secs: int) -> Optional[float]:
    for sec, px in reversed(hist):
        if sec <= cur_sec - secs:
            return px if cur_sec - sec <= secs + 5 else None
    return None


def ema(vals, n: int) -> float:
    k = 2.0 / (n + 1)
    e = vals[0]
    for v in vals[1:]:
        e = v * k + e * (1 - k)
    return e


def rsi(closes, n: int = 14) -> Optional[float]:
    if len(closes) < n + 1:
        return None
    gains = losses = 0.0
    for i in range(1, n + 1):
        d = closes[i] - closes[i - 1]
        gains += max(d, 0.0)
        losses += max(-d, 0.0)
    ag, al = gains / n, losses / n
    for i in range(n + 1, len(closes)):
        d = closes[i] - closes[i - 1]
        ag = (ag * (n - 1) + max(d, 0.0)) / n
        al = (al * (n - 1) + max(-d, 0.0)) / n
    if al == 0:
        return 100.0 if ag > 0 else 50.0
    return 100.0 - 100.0 / (1.0 + ag / al)


def rating_bucket(agree: int) -> str:
    return "6-8" if agree >= 6 else ("4-5" if agree >= 4 else "0-3")


def compute_checks(price: float, cur_sec: int, hist, sigma: float, z: float,
                   hi: float, lo: float, closes=None, flow=None) -> dict:
    """Eight checks, each voting UP, DOWN or None (no opinion / no data yet).
    closes = recent 1-minute candle closes (oldest first).
    flow   = (taker_buy_volume, taker_sell_volume) over the last 60 seconds.
    Many checks lean on the same recent price, so they are NOT independent:
    agreement is a rough strength gauge, not a probability."""
    votes = {}
    votes["Price vs. open"] = "UP" if z >= 0.126 else ("DOWN" if z <= -0.126 else None)
    votes["Gap is large"] = "UP" if z >= 1.0 else ("DOWN" if z <= -1.0 else None)
    for name, secs in (("Last 60s trend", 60), ("Last 15s trend", 15)):
        past = _past_price(hist, cur_sec, secs)
        if past is None:
            votes[name] = None
        else:
            zm = math.log(price / past) / (max(sigma, 1e-9) * math.sqrt(secs))
            votes[name] = vote_from(zm, 0.3)
    if hi > lo and (hi - lo) / price >= sigma * math.sqrt(30):
        pos = (price - lo) / (hi - lo)
        votes["Top or bottom of range"] = "UP" if pos >= 0.75 else ("DOWN" if pos <= 0.25 else None)
    else:
        votes["Top or bottom of range"] = None
    # candle indicators (1-minute candles)
    if closes is not None and len(closes) >= 22:
        d = (ema(closes, 9) - ema(closes, 21)) / price
        votes["Candles: EMA 9 vs 21"] = vote_from(d, 0.05 * max(sigma, 1e-9) * math.sqrt(60))
    else:
        votes["Candles: EMA 9 vs 21"] = None
    r = rsi(closes) if closes else None
    votes["Candles: RSI 14"] = None if r is None else ("UP" if r >= 55 else ("DOWN" if r <= 45 else None))
    # actual trades: who is hitting the book (taker buys vs taker sells)
    if flow and flow[0] + flow[1] > 0:
        votes["Trades: buy vs sell flow"] = vote_from((flow[0] - flow[1]) / (flow[0] + flow[1]), 0.15)
    else:
        votes["Trades: buy vs sell flow"] = None
    return votes


class Vol:
    """EWMA estimate of per-second log-return volatility."""

    def __init__(self, lam: float = 0.997, warmup: int = 120):
        self.lam = lam
        self.warmup = warmup
        self.var: Optional[float] = None
        self.n = 0
        self.last_sec: Optional[int] = None
        self.last_px: Optional[float] = None

    def update(self, ts: float, px: float) -> None:
        sec = int(ts)
        if self.last_sec is None:
            self.last_sec, self.last_px = sec, px
            return
        if sec <= self.last_sec:
            return
        k = sec - self.last_sec
        r = math.log(px / self.last_px)
        v = r * r / k
        self.var = v if self.var is None else self.lam * self.var + (1 - self.lam) * v
        self.n += 1
        self.last_sec, self.last_px = sec, px

    @property
    def ready(self) -> bool:
        return self.var is not None and self.n >= self.warmup

    @property
    def sigma(self) -> Optional[float]:
        if not self.ready:
            return None
        return max(math.sqrt(self.var), 1e-6)


# --------------------------------------------------------------------------
# Polymarket market data (read-only, public endpoints)
# --------------------------------------------------------------------------
def http_json(url: str, timeout: float = 5.0):
    req = urllib.request.Request(url, headers={"User-Agent": "btc15-bot/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def find_market(start_ts: int) -> Optional[Tuple[str, str]]:
    """Return (up_token_id, down_token_id) for the round starting at start_ts."""
    data = http_json("%s?slug=btc-updown-15m-%d" % (GAMMA_URL, start_ts))
    if not data:
        return None
    m = data[0] if isinstance(data, list) else data
    outcomes = m.get("outcomes")
    tokens = m.get("clobTokenIds")
    if isinstance(outcomes, str):
        outcomes = json.loads(outcomes)
    if isinstance(tokens, str):
        tokens = json.loads(tokens)
    if not outcomes or not tokens:
        return None
    mapping = {str(o).strip().lower(): t for o, t in zip(outcomes, tokens)}
    up, down = mapping.get("up"), mapping.get("down")
    if not up or not down:
        return None
    return str(up), str(down)


def get_asks(token_id: str) -> List[Tuple[float, float]]:
    book = http_json("%s?token_id=%s" % (CLOB_BOOK_URL, token_id))
    return sorted((float(a["price"]), float(a["size"])) for a in book.get("asks", []))


def fetch_candles():
    """Last ~300 one-minute BTC-USD candles from Coinbase (public endpoint)."""
    data = http_json("https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=60", 8.0)
    rows = []
    for t, low, high, op, close, _vol in data:
        rows.append((int(t), float(op), float(high), float(low), float(close)))
    return rows


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
@dataclass
class Round:
    start: int
    ref: float
    tokens: Optional[Tuple[str, str]] = None
    next_market_try: float = 0.0
    next_eval: float = 0.0
    trade: Optional[dict] = None
    calib_p: Optional[float] = None
    call: Optional[dict] = None
    done: bool = False
    hi: float = 0.0
    lo: float = 0.0
    cur_side: Optional[str] = None
    flip_times: list = field(default_factory=list)


class Engine:
    def __init__(self, args, fetch_market: Callable, fetch_asks: Callable, csv_path: str):
        self.a = args
        self.fetch_market = fetch_market
        self.fetch_asks = fetch_asks
        self.csv_path = csv_path
        self.vol = Vol()
        self.price: Optional[float] = None
        self.last_ts = 0.0
        self.opens = {}
        self.rounds = {}
        self.calib: List[Tuple[float, float]] = []
        self.stats = {"n": 0, "wins": 0, "pnl": 0.0, "staked": 0.0, "void": 0,
                      "calls": 0, "call_wins": 0, "waits": 0}
        self.call_history: List[dict] = []
        self.by_rating: dict = {}
        self.hist = deque(maxlen=130)
        self.hist_sec: Optional[int] = None
        self.candles: dict = {}
        self.trades = deque(maxlen=6000)
        self.extra: dict = {"checks": {}, "agree": 0, "flips": 0, "flip_label": "-"}
        self.last_status = 0.0
        self.lock = threading.Lock()
        self.cur: Optional[Round] = None
        self.live: dict = {}
        self.history: List[dict] = []
        self.started = time.time()

    # called from the feed
    def on_tick(self, ts: float, px: float) -> None:
        with self.lock:
            self.price = px
            self.last_ts = ts
            self.vol.update(ts, px)
            if int(ts) != self.hist_sec:
                self.hist.append((int(ts), px))
                self.hist_sec = int(ts)
            m = int(ts // 60) * 60
            c = self.candles.get(m)
            if c is None:
                self.candles[m] = [px, px, px, px]
                if len(self.candles) > 150:
                    for k in sorted(self.candles)[:-130]:
                        del self.candles[k]
            else:
                c[1] = max(c[1], px)
                c[2] = min(c[2], px)
                c[3] = px
            rs = int(ts // ROUND) * ROUND
            if rs not in self.opens and ts - rs <= self.a.open_window:
                self.opens[rs] = px
                for k in [k for k in self.opens if k < rs - 4 * ROUND]:
                    del self.opens[k]

    def on_trade(self, ts: float, size: float, taker_buy: bool) -> None:
        with self.lock:
            self.trades.append((ts, size, taker_buy))

    def seed_candles(self, rows) -> None:
        """rows: (minute_epoch, open, high, low, close). Fills history so
        EMA/RSI work immediately instead of after 22 minutes."""
        with self.lock:
            for t, o, h, l, c in rows:
                if t not in self.candles:
                    self.candles[t] = [o, h, l, c]

    # called about once per second
    def step(self, now: float) -> None:
        with self.lock:
            price, ts, sigma = self.price, self.last_ts, self.vol.sigma
            opens = dict(self.opens)
            hist = list(self.hist)
            closes = [self.candles[k][3] for k in sorted(self.candles)][-60:]
            buy = sell = 0.0
            for t_, sz, tb in self.trades:
                if t_ >= now - 60:
                    if tb:
                        buy += sz
                    else:
                        sell += sz
            flow = (buy, sell)
        self._settle(now, opens)
        self._trade(now, price, ts, sigma, opens, hist, closes, flow)

    def _settle(self, now: float, opens: dict) -> None:
        for rs, r in list(self.rounds.items()):
            if r.done:
                continue
            nxt = rs + ROUND
            if nxt in opens:
                close = opens[nxt]
            elif now > nxt + self.a.open_window + 5:
                close = None
            else:
                continue
            r.done = True
            if close is None:
                if r.trade:
                    self.stats["void"] += 1
                    self._write(r, "VOID", 0.0)
                    log("Round %d VOID (no close price captured), trade refunded" % rs)
            else:
                up = close >= r.ref
                if r.calib_p is not None:
                    self.calib.append((r.calib_p, 1.0 if up else 0.0))
                if r.call:
                    cwin = (r.call["side"] == "UP") == up
                    self.stats["calls"] += 1
                    self.stats["call_wins"] += 1 if cwin else 0
                    br = self.by_rating.setdefault(rating_bucket(r.call.get("agree", 0)), [0, 0])
                    br[0] += 1
                    br[1] += 1 if cwin else 0
                    self.call_history.append({"round": rs, "side": r.call["side"],
                                              "p": round(r.call["p"], 3),
                                              "result": "WIN" if cwin else "LOSS"})
                    del self.call_history[:-50]
                else:
                    self.stats["waits"] += 1
                if r.trade:
                    t = r.trade
                    win = (t["side"] == "UP") == up
                    pnl = settle_pnl(t["stake"], t["shares"], t["fee"], win)
                    self.stats["n"] += 1
                    self.stats["wins"] += 1 if win else 0
                    self.stats["pnl"] += pnl
                    self.stats["staked"] += t["stake"]
                    self._write(r, "WIN" if win else "LOSS", pnl)
                    self.history.append({"round": rs, "side": t["side"], "p": round(t["p"], 3),
                                         "price": round(t["avg"], 3),
                                         "result": "WIN" if win else "LOSS", "pnl": round(pnl, 2)})
                    del self.history[:-50]
                    log("SETTLED %s %s  pnl %+.2f" % (t["side"], "WIN" if win else "LOSS", pnl))
                    self._summary()
            del self.rounds[rs]

    def _trade(self, now, price, ts, sigma, opens, hist, closes=None, flow=None) -> None:
        rs = int(now // ROUND) * ROUND
        if rs in opens and rs not in self.rounds:
            self.rounds[rs] = Round(rs, opens[rs])
        r = self.rounds.get(rs)
        if r is None or price is None or sigma is None:
            return
        if now - ts > self.a.max_stale:
            return
        elapsed = now - rs
        left = ROUND - elapsed
        p_up = prob_up(price, r.ref, sigma, left, self.a.vol_mult)
        if r.calib_p is None and elapsed >= self.a.calib_at:
            r.calib_p = p_up
        if r.hi == 0.0:
            r.hi = r.lo = r.ref
        r.hi, r.lo = max(r.hi, price), min(r.lo, price)
        z = math.log(price / r.ref) / (sigma * self.a.vol_mult * math.sqrt(max(left, 1.0)))
        votes = compute_checks(price, int(now), hist, sigma, z, r.hi, r.lo, closes, flow)
        side_now = "UP" if p_up >= 0.5 else "DOWN"
        agree = sum(1 for v in votes.values() if v == side_now)
        new_side = "UP" if p_up >= 0.53 else ("DOWN" if p_up <= 0.47 else r.cur_side)
        if new_side != r.cur_side:
            if r.cur_side is not None:
                r.flip_times.append(now)
            r.cur_side = new_side
        r.flip_times = [t for t in r.flip_times if now - t <= 300]
        nf = len(r.flip_times)
        self.extra = {"checks": votes, "agree": agree, "total": len(votes), "flips": nf,
                      "flip_label": "Stable" if nf <= 1 else ("Choppy" if nf <= 4 else "Very choppy")}
        self.cur = r
        self.live = {"price": price, "ref": r.ref, "gap_pct": 100 * math.log(price / r.ref),
                     "sigma": sigma, "left": int(left), "p_up": p_up, "ts": now}
        if now - self.last_status >= self.a.status_every:
            self.last_status = now
            log("BTC %.2f | gap %+.4f%% | sigma/s %.6f | left %3ds | P(up) %.3f%s" % (
                price, 100 * math.log(price / r.ref), sigma, left, p_up,
                " | in trade" if r.trade else ""))
        if r.call is None and self.a.min_elapsed <= elapsed <= ROUND - self.a.min_left:
            ps = max(p_up, 1.0 - p_up)
            if ps >= self.a.call_prob and agree >= self.a.min_agree:
                r.call = {"side": "UP" if p_up >= 0.5 else "DOWN", "p": ps, "elapsed": elapsed,
                          "agree": agree}
                log("SIGNAL LOCKED: %s (%.0f%%, %d/%d checks) at t+%ds" % (
                    r.call["side"], 100 * ps, agree, len(votes), int(elapsed)))
        if r.trade is not None:
            return
        if not (self.a.min_elapsed <= elapsed <= ROUND - self.a.min_left):
            return
        if now < r.next_eval:
            return
        r.next_eval = now + self.a.eval_every
        if self.stats["pnl"] <= -self.a.max_loss:
            return  # kill switch
        self._try_enter(r, p_up, now, sigma, price, elapsed)

    def _try_enter(self, r: Round, p_up: float, now: float, sigma: float,
                   price: float, elapsed: float) -> None:
        side = "UP" if p_up >= 0.5 else "DOWN"
        p = p_up if side == "UP" else 1.0 - p_up
        if p < self.a.min_prob or self.extra.get("agree", 0) < self.a.min_agree:
            return
        if r.tokens is None:
            if now < r.next_market_try:
                return
            try:
                r.tokens = self.fetch_market(r.start)
            except Exception as e:
                log("market lookup error: %s" % e)
            if r.tokens is None:
                r.next_market_try = now + 10
                return
        token = r.tokens[0] if side == "UP" else r.tokens[1]
        try:
            asks = self.fetch_asks(token)
        except Exception as e:
            log("order book error: %s" % e)
            return
        d = decide(p, asks, self.a.stake, self.a.fee_rate, self.a.min_edge, self.a.max_price)
        if d is None:
            return
        r.trade = {
            "side": side, "p": p, "sigma": sigma, "elapsed": elapsed,
            "gap_pct": 100 * math.log(price / r.ref), "stake": self.a.stake,
            "avg": d["avg"], "shares": d["shares"], "fee": d["fee"], "edge": d["edge"],
        }
        log("PAPER BUY %s | p %.3f | avg price %.3f | edge %+.3f | %.1f shares | t+%ds" % (
            side, p, d["avg"], d["edge"], d["shares"], int(elapsed)))

    def _write(self, r: Round, result: str, pnl: float) -> None:
        t = r.trade
        new = not os.path.exists(self.csv_path)
        with open(self.csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if new:
                w.writeheader()
            w.writerow({
                "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
                "round_start": r.start, "elapsed_s": int(t["elapsed"]), "side": t["side"],
                "p_win": round(t["p"], 4), "sigma_sec": round(t["sigma"], 8),
                "gap_pct": round(t["gap_pct"], 5), "avg_price": round(t["avg"], 4),
                "shares": round(t["shares"], 4), "stake": t["stake"],
                "fee": round(t["fee"], 5), "edge": round(t["edge"], 4),
                "result": result, "pnl": round(pnl, 4),
            })

    def snapshot(self) -> dict:
        s = self.stats
        r = self.cur
        t = r.trade if r else None
        brier = (sum((p - o) ** 2 for p, o in self.calib) / len(self.calib)
                 if self.calib else None)
        lp = self.live.get("p_up") if self.vol.ready else None
        if lp is None:
            sig = "WAIT"
        elif lp >= self.a.call_prob and self.extra["agree"] >= self.a.min_agree:
            sig = "UP"
        elif lp <= 1.0 - self.a.call_prob and self.extra["agree"] >= self.a.min_agree:
            sig = "DOWN"
        else:
            sig = "WAIT"
        return {
            "signal": sig,
            "checks": self.extra["checks"], "agree": self.extra["agree"],
            "total": self.extra.get("total", 8),
            "flips": self.extra["flips"], "flip_label": self.extra["flip_label"],
            "by_rating": {str(k): v for k, v in sorted(self.by_rating.items(), reverse=True)},
            "call": ({"side": r.call["side"], "p": round(r.call["p"], 3)} if r and r.call else None),
            "calls": s["calls"], "call_wins": s["call_wins"], "waits": s["waits"],
            "call_history": list(reversed(self.call_history[-10:])),
            "live": self.live, "now": time.time(), "uptime": int(time.time() - self.started),
            "warm": self.vol.ready, "trade": ({"side": t["side"], "avg": round(t["avg"], 3),
                                               "p": round(t["p"], 3)} if t else None),
            "n": s["n"], "wins": s["wins"], "pnl": round(s["pnl"], 2),
            "staked": s["staked"], "brier": brier, "calib_n": len(self.calib),
            "history": list(reversed(self.history[-15:])),
        }

    def _summary(self) -> None:
        s = self.stats
        wr = 100.0 * s["wins"] / s["n"] if s["n"] else 0.0
        roi = 100.0 * s["pnl"] / s["staked"] if s["staked"] else 0.0
        brier = (sum((p - o) ** 2 for p, o in self.calib) / len(self.calib)
                 if self.calib else float("nan"))
        log("TOTAL trades %d | win rate %.1f%% | pnl %+.2f | ROI %+.2f%% | "
            "model Brier %.4f (0.25 = coin flip, n=%d)" % (
                s["n"], wr, s["pnl"], roi, brier, len(self.calib)))


# --------------------------------------------------------------------------
# Live price feed
# --------------------------------------------------------------------------
async def feed(engine: Engine, source: str) -> None:
    try:
        import websockets
    except ImportError:  # auto-install so beginners never need pip
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "websockets"])
        import websockets
    while True:
        try:
            if source == "coinbase":
                async with websockets.connect("wss://ws-feed.exchange.coinbase.com",
                                              ping_interval=20) as ws:
                    await ws.send(json.dumps({"type": "subscribe",
                                              "product_ids": ["BTC-USD"],
                                              "channels": ["ticker", "matches"]}))
                    log("Connected to Coinbase feed")
                    async for msg in ws:
                        d = json.loads(msg)
                        typ = d.get("type")
                        if typ == "ticker" and "price" in d:
                            engine.on_tick(time.time(), float(d["price"]))
                        elif typ == "match" and "size" in d:
                            # 'side' is the MAKER side: a sell maker means a taker BUY
                            engine.on_trade(time.time(), float(d["size"]), d.get("side") == "sell")
            else:
                async with websockets.connect("wss://stream.binance.com:9443/ws/btcusdt@trade",
                                              ping_interval=20) as ws:
                    log("Connected to Binance feed")
                    async for msg in ws:
                        d = json.loads(msg)
                        if "p" in d:
                            engine.on_tick(time.time(), float(d["p"]))
                            engine.on_trade(time.time(), float(d.get("q", 0)), not d.get("m", False))
        except Exception as e:
            log("feed error: %s (reconnecting in 2s)" % e)
            await asyncio.sleep(2)


async def run_paper(args, port: Optional[int] = None) -> None:
    engine = Engine(args, find_market, get_asks, args.csv)
    if port:
        start_web(engine, port)
    log("Paper trading started | stake $%.2f | min edge %.3f | min prob %.2f | log: %s" % (
        args.stake, args.min_edge, args.min_prob, args.csv))
    log("Warming up volatility estimate (~2 min). Rounds already in progress are skipped.")
    try:
        rows = await asyncio.get_running_loop().run_in_executor(None, fetch_candles)
        engine.seed_candles(rows)
        log("Loaded %d one-minute candles from Coinbase" % len(rows))
    except Exception as e:
        log("Could not load candle history (%s); candles will build from live data" % e)
    task = asyncio.ensure_future(feed(engine, args.feed))
    try:
        while True:
            await asyncio.sleep(1)
            try:
                await asyncio.get_running_loop().run_in_executor(None, engine.step, time.time())
            except Exception as e:
                log("step error: %s" % e)
    finally:
        task.cancel()
        engine._summary()


# --------------------------------------------------------------------------
# Tiny web dashboard (standard library only)
# --------------------------------------------------------------------------
PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>BTC 15m Paper Bot</title>
<style>
body{font-family:-apple-system,system-ui,sans-serif;background:#0f1419;color:#e6e6e6;margin:0;padding:16px;max-width:520px;margin:auto}
h1{font-size:18px;margin:0 0 12px}
.card{background:#1a212b;border-radius:12px;padding:14px;margin-bottom:12px}
.big{font-size:28px;font-weight:700}.row{display:flex;justify-content:space-between;margin:4px 0}
.g{color:#3ddc84}.r{color:#ff5c5c}.m{color:#8b98a5;font-size:13px}
.bar{height:10px;background:#ff5c5c;border-radius:5px;overflow:hidden;margin-top:8px}
.bar div{height:100%;background:#3ddc84}
table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:5px 2px;text-align:left}
</style></head><body>
<h1>BTC 15-min Paper Bot <span class="m">(fake money)</span></h1>
<div class="card" style="text-align:center"><div class="m">Live signal</div>
<div class="big" id="sig" style="font-size:44px">WAIT</div>
<div class="m" id="call">Locked call this round: none yet</div></div>
<div class="card"><b>Checks</b> <span class="m" id="agree"></span>
<table id="chk"></table>
<div class="row" style="margin-top:6px"><span>Flip Watch (last 5 min)</span><span id="flip">-</span></div>
<div class="m">Checks overlap (most lean on recent price), so they are not independent. Candles and trade flow fill in after a minute or two of live data.</div></div>
<div class="card"><b>Win Tracker</b> <span class="m">(each round's first call, graded at settlement)</span>
<div class="row"><span>Calls made</span><span id="calls">0</span></div>
<div class="row"><span>Correct</span><span id="cacc">-</span></div>
<div class="row"><span>Rounds with no call (WAIT)</span><span id="waits">0</span></div>
<div class="m" style="margin-top:8px">Accuracy by number of checks agreeing</div><table id="byr"></table>
<table id="chist"></table></div>
<div class="card"><div class="m" id="st">Loading...</div>
<div class="big" id="px">-</div>
<div class="row"><span>Gap vs round open</span><span id="gap">-</span></div>
<div class="row"><span>Time left</span><span id="left">-</span></div>
<div class="row"><span>P(up)</span><span id="pup">-</span></div>
<div class="bar"><div id="bar" style="width:50%"></div></div>
<div class="row" style="margin-top:10px"><span>Open trade</span><span id="tr">none</span></div></div>
<div class="card"><div class="row"><span>Trades</span><span id="n">0</span></div>
<div class="row"><span>Win rate</span><span id="wr">-</span></div>
<div class="row"><span>P&amp;L</span><span id="pnl">-</span></div>
<div class="row"><span>ROI</span><span id="roi">-</span></div>
<div class="row"><span>Model Brier</span><span id="br">-</span></div>
<div class="m">Brier: 0.25 = coin flip, lower is better. Judge after 200+ trades.</div></div>
<div class="card"><b>Recent trades</b><table id="hist"></table></div>
<script>
function f(x,d){return x==null?"-":Number(x).toFixed(d)}
async function tick(){try{
const j=await (await fetch("/api")).json();const l=j.live||{};
document.getElementById("st").textContent=j.warm?"Running":"Warming up (about 2 min)...";
document.getElementById("px").textContent=l.price?"$"+f(l.price,2):"-";
document.getElementById("gap").textContent=l.gap_pct!=null?f(l.gap_pct,4)+"%":"-";
document.getElementById("left").textContent=l.left!=null?l.left+"s":"-";
document.getElementById("pup").textContent=l.p_up!=null?f(l.p_up*100,1)+"%":"-";
document.getElementById("bar").style.width=(l.p_up!=null?l.p_up*100:50)+"%";
document.getElementById("tr").textContent=j.trade?j.trade.side+" @ "+j.trade.avg+" (p "+j.trade.p+")":"none";
const sg=document.getElementById("sig");sg.textContent=j.signal;sg.className="big "+(j.signal=="UP"?"g":j.signal=="DOWN"?"r":"m");sg.style.fontSize="44px";
document.getElementById("call").textContent=j.call?"Locked call this round: "+j.call.side+" ("+f(j.call.p*100,0)+"%)":"Locked call this round: none yet";
document.getElementById("agree").textContent=(j.agree||0)+"/"+(j.total||8)+" agree";
document.getElementById("chk").innerHTML=Object.entries(j.checks||{}).map(([k,v])=>"<tr><td>"+k+"</td><td class="+(v=="UP"?"g":v=="DOWN"?"r":"m")+">"+(v||"no vote")+"</td></tr>").join("");
document.getElementById("flip").textContent=(j.flip_label||"-")+" ("+(j.flips||0)+" flips)";
document.getElementById("byr").innerHTML=Object.entries(j.by_rating||{}).map(([k,v])=>"<tr><td>"+k+" of "+(j.total||8)+" agreed</td><td>"+v[1]+" of "+v[0]+" correct</td></tr>").join("")||"<tr><td class=m>No graded calls yet</td></tr>";
document.getElementById("calls").textContent=j.calls;
document.getElementById("cacc").textContent=j.calls?j.call_wins+" / "+j.calls+" ("+f(100*j.call_wins/j.calls,1)+"%)":"-";
document.getElementById("waits").textContent=j.waits;
document.getElementById("chist").innerHTML=j.call_history.map(h=>"<tr><td>"+h.side+"</td><td>"+f(h.p*100,0)+"%</td><td class="+(h.result=="WIN"?"g":"r")+">"+h.result+"</td></tr>").join("");
document.getElementById("n").textContent=j.n;
document.getElementById("wr").textContent=j.n?f(100*j.wins/j.n,1)+"%":"-";
const p=document.getElementById("pnl");p.textContent=(j.pnl>=0?"+$":"-$")+Math.abs(j.pnl).toFixed(2);p.className=j.pnl>=0?"g":"r";
document.getElementById("roi").textContent=j.staked?f(100*j.pnl/j.staked,2)+"%":"-";
document.getElementById("br").textContent=j.brier!=null?f(j.brier,4)+" (n="+j.calib_n+")":"-";
document.getElementById("hist").innerHTML=j.history.map(h=>"<tr><td>"+h.side+"</td><td>"+h.price+"</td><td class="+(h.result=="WIN"?"g":"r")+">"+h.result+"</td><td>"+(h.pnl>=0?"+":"")+h.pnl+"</td></tr>").join("")||"<tr><td class=m>No settled trades yet</td></tr>";
}catch(e){document.getElementById("st").textContent="Connection problem..."}}
tick();setInterval(tick,3000);
</script></body></html>"""


def start_web(engine: Engine, port: int) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/api":
                self._send(200, "application/json", json.dumps(engine.snapshot()).encode())
            elif path == "/health":
                self._send(200, "text/plain", b"ok")
            elif path == "/csv":
                data = open(engine.csv_path, "rb").read() if os.path.exists(engine.csv_path) else b""
                self._send(200, "text/csv", data)
            elif path == "/":
                self._send(200, "text/html; charset=utf-8", PAGE.encode())
            else:
                self._send(404, "text/plain", b"not found")

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log("Dashboard on port %d" % port)


# --------------------------------------------------------------------------
# CLI + self test
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="BTC 15-minute paper-trading bot")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("selftest", help="offline tests")
    for name, desc in (("paper", "live data, fake money"),
                       ("serve", "paper bot + web dashboard")):
        q = sub.add_parser(name, help=desc)
        q.add_argument("--feed", choices=["coinbase", "binance"], default="coinbase")
        q.add_argument("--stake", type=float, default=10.0, help="dollars per trade")
        q.add_argument("--min-edge", type=float, default=0.04, help="min P(win) - cost per share")
        q.add_argument("--min-prob", type=float, default=0.60, help="min model P(win) to consider")
        q.add_argument("--max-price", type=float, default=0.97, help="never pay more than this")
        q.add_argument("--fee-rate", type=float, default=0.25, help="taker fee model; verify")
        q.add_argument("--vol-mult", type=float, default=1.10, help="inflate vol for fat tails")
        q.add_argument("--min-elapsed", type=float, default=60, help="no entries before this")
        q.add_argument("--min-left", type=float, default=15, help="no entries in final N sec")
        q.add_argument("--eval-every", type=float, default=2.0)
        q.add_argument("--max-loss", type=float, default=100.0, help="kill switch (paper $)")
        q.add_argument("--max-stale", type=float, default=5.0, help="max price age in sec")
        q.add_argument("--open-window", type=float, default=5.0)
        q.add_argument("--calib-at", type=float, default=450.0)
        q.add_argument("--status-every", type=float, default=30.0)
        q.add_argument("--min-agree", type=int, default=5,
                       help="checks (of 8) that must agree before an UP/DOWN call; 0 = off")
        q.add_argument("--call-prob", type=float, default=0.65,
                       help="model confidence needed to show UP/DOWN instead of WAIT")
        q.add_argument("--csv", default="paper_trades.csv")
        if name == "serve":
            q.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8080")))
    return p


def selftest() -> None:
    import random

    # 1. probability sanity
    assert abs(prob_up(100, 100, 0.0003, 300) - 0.5) < 1e-9
    assert prob_up(101, 100, 0.0003, 30) > 0.999
    assert prob_up(99, 100, 0.0003, 30) < 0.001
    assert prob_up(100.0001, 100, 0.0003, 0) == 1.0
    print("ok  probability model")

    # 2. fills, fees, pnl
    f = fill([(0.5, 10), (0.6, 10)], 8.0)
    assert f is not None and abs(f[1] - 15.0) < 1e-9 and abs(f[0] - 8 / 15) < 1e-9
    assert fill([(0.5, 10)], 8.0) is None
    assert abs(fee_per_share(0.5, 0.25) - 0.0078125) < 1e-9
    assert abs(settle_pnl(10, 20, 0.1, True) - 9.9) < 1e-9
    assert abs(settle_pnl(10, 20, 0.1, False) + 10.1) < 1e-9
    assert decide(0.9, [(0.5, 1000)], 10, 0.25, 0.04, 0.97) is not None
    assert decide(0.52, [(0.5, 1000)], 10, 0.25, 0.04, 0.97) is None
    assert decide(0.99, [(0.98, 1000)], 10, 0.25, 0.04, 0.97) is None
    print("ok  fills, fees, pnl, entry rule")

    hist = [(i, 60000 + i * 5.0) for i in range(100)]
    v = compute_checks(60000 + 99 * 5.0, 99, hist, 0.0003, 2.0, 60000 + 99 * 5.0, 60000.0)
    assert len(v) == 8 and [k for k, x in v.items() if x == "UP"] == list(v)[:5], v
    closes = [60000 + i * 10.0 for i in range(40)]
    v = compute_checks(60495.0, 99, hist, 0.0003, 2.0, 60495.0, 60000.0, closes, (5.0, 1.0))
    assert all(x == "UP" for x in v.values()), v
    v = compute_checks(60000.0, 99, [(i, 60000.0) for i in range(100)], 0.0003, 0.0, 60000.0, 60000.0)
    assert all(x is None for x in v.values()), v
    falling = [60000 - i * 10.0 for i in range(40)]
    v = compute_checks(59610.0, 99, hist, 0.0003, -2.0, 60000.0, 59500.0, falling, (1.0, 5.0))
    assert v["Candles: EMA 9 vs 21"] == "DOWN" and v["Candles: RSI 14"] == "DOWN" \
        and v["Trades: buy vs sell flow"] == "DOWN", v
    assert rsi([1, 2, 3, 4, 5] * 4) is not None and abs(ema([5.0] * 30, 9) - 5.0) < 1e-9
    assert rating_bucket(7) == "6-8" and rating_bucket(4) == "4-5" and rating_bucket(2) == "0-3"
    print("ok  eight checks (price, candles, trade flow)")

    # 3. calibration on simulated random-walk data
    rng = random.Random(7)
    sig, px, ref, p = 0.0003, 60000.0, None, None
    vol = Vol()
    cal = []
    for i in range(1500 * ROUND + 1):
        px *= math.exp(sig * rng.gauss(0, 1))
        vol.update(i, px)
        s = i % ROUND
        if s == 0:
            if ref is not None and p is not None:
                cal.append((p, 1.0 if px >= ref else 0.0))
            ref, p = px, None
        elif s == 450 and vol.ready:
            p = prob_up(px, ref, vol.sigma, ROUND - 450)
    brier = sum((a - b) ** 2 for a, b in cal) / len(cal)
    buckets = {}
    for a, b in cal:
        buckets.setdefault(min(int(a * 10), 9), []).append((a, b))
    dev, tot = 0.0, 0
    for items in buckets.values():
        if len(items) >= 30:
            dev += abs(sum(a for a, _ in items) - sum(b for _, b in items))
            tot += len(items)
    avg_dev = dev / tot
    assert brier < 0.20, brier
    assert avg_dev < 0.05, avg_dev
    print("ok  calibration on %d simulated rounds (Brier %.3f, avg bucket error %.3f)" % (
        len(cal), brier, avg_dev))

    # 4. engine mechanics with fake clock and fake market
    args = build_parser().parse_args(["paper", "--min-agree", "0"])
    tmp = os.path.join(tempfile.mkdtemp(), "t.csv")
    eng = Engine(args, lambda start: ("U", "D"), lambda tok: [(0.50, 1e6)], tmp)
    rng = random.Random(11)
    base = 2_000_000 * ROUND
    px = 60000.0
    for t in range(base - 400, base + 3 * ROUND + 12):
        px *= math.exp(0.0004 * rng.gauss(0, 1))
        eng.on_tick(float(t), px)
        eng.step(float(t))
    rows = list(csv.DictReader(open(tmp))) if os.path.exists(tmp) else []
    assert eng.stats["n"] + eng.stats["void"] == len(rows)
    assert len(rows) >= 1, "engine never traded in the fake-market test"
    assert eng.stats["calls"] + eng.stats["waits"] == 3, eng.stats
    assert 0 <= eng.stats["call_wins"] <= eng.stats["calls"]
    snap = eng.snapshot()
    assert set(snap["checks"]) and snap["flip_label"] in ("Stable", "Choppy", "Very choppy")
    assert sum(v[0] for v in eng.by_rating.values()) == eng.stats["calls"]
    assert len(eng.rounds) <= 1, "old rounds were not settled"
    assert abs(sum(float(r["pnl"]) for r in rows) - eng.stats["pnl"]) < 0.01
    print("ok  engine end-to-end (%d paper trades, pnl %+.2f)" % (len(rows), eng.stats["pnl"]))
    print("\nAll self tests passed.")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args(sys.argv[1:] or ["serve"])  # no arguments = serve
    if args.cmd == "selftest":
        selftest()
    elif args.cmd in ("paper", "serve"):
        port = args.port if args.cmd == "serve" else None
        try:
            asyncio.run(run_paper(args, port))
        except KeyboardInterrupt:
            log("Stopped.")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
