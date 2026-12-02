"""BTC scalp race bot for agent-fun/bars-replay/v1 (CBBTC vs USDC, 1-minute bars).

Strategy (long only, at most one position, deterministic integer math only):

- Core position: spend 85% of the starting capital on CBBTC in the first bars and
  hold it to the end of the window (the replay flattens it at the last close).
  This captures the window's drift, which is what pays for the scalp layer.
- Scalp layer: with the remaining cash, buy dips of at least 25 bps below the
  20-bar simple moving average of closes, sized at 12% of starting capital, and
  exit the whole scalp slice at +35 bps, -30 bps, or after 22 bars. A round trip
  at this size costs roughly 15 bps in fees, slippage and impact, so the exits
  demand a move well clear of costs.
- Pace filler: the race bar needs at least 20 filled orders in 240 bars. The bot
  tracks its filled-order count against a pace of 23 orders by bar 220 and, when
  behind, takes small (120 USDC) round trips on mild 10 bps dips below
  the 10-bar average (unconditionally when badly behind), exiting at +24 bps,
  -12 bps, or 9 bars; open scalps are cut short while behind pace so the slot
  frees up. If cash ever falls below the minimum notional while behind pace, a
  small slice of the core is sold to fund further orders.

All decisions use integer arithmetic on bar closes and fill records only: no
clock, no environment, no randomness, so two executions reply byte for byte.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOL = "CBBTC"
MAX_SLIPPAGE_BPS = 150

CORE_PCT = 85            # percent of starting capital spent on the core buy
SCALP_PCT = 12           # percent of starting capital per dip scalp
DIP_BPS = 25             # buy when close is this far below SMA20
SCALP_TP_BPS = 35
SCALP_SL_BPS = 30
SCALP_MAX_HOLD = 22      # bars from the fill bar

PACE_TARGET = 23         # filled orders wanted by PACE_BY (bar needs 20)
PACE_BY = 220
FILLER_DIP_BPS = 10      # mild dip below SMA10 for pace trades
FILLER_TP_BPS = 24
FILLER_SL_BPS = 12
FILLER_MAX_HOLD = 9
# 120 USDC of the 1,000 USDC start: comfortably above the 100 USDC minimum
# notional, so a scalp sell (which does not empty the position while the core
# is held) is never refused as below_min_notional at its stop-loss.
FILLER_NOTIONAL_PCT = 12


class Bot:
    def __init__(self):
        self.closes = []          # CBBTC closes (ints), one per bar seen
        self.trades = 0           # filled orders so far (flatten excluded)
        self.core_qty = 0
        self.core_bought = False
        self.scalp_qty = 0
        self.scalp_px = 0         # fill price of the open scalp slice
        self.scalp_fill_seq = -1  # seq of the batch that reported the scalp fill
        self.scalp_kind = None    # "dip" or "fill"
        self.pending = None       # kind of the order awaiting its fill record
        self.cooldown_until = -1  # seq before which no new order is sent (after a rejection)
        self.start_cash = 0
        self.min_notional = 0

    def on_hello(self, state):
        self.start_cash = int(state.hello["capital"]["quote_units"])
        self.min_notional = int(state.hello["fees"]["min_notional_quote_units"])

    def _apply_fills(self, batch):
        for fill in batch["fills"]:
            if fill["client_id"].startswith("_"):
                continue
            if fill["status"] != "filled":
                if self.pending is not None:
                    self.pending = None
                    # Do not resend a refused order bar after bar; wait a few bars.
                    self.cooldown_until = batch["seq"] + 3
                continue
            self.trades += 1
            qty = int(fill["qty"])
            kind = self.pending
            self.pending = None
            if kind == "core_buy":
                self.core_qty += qty
                self.core_bought = True
            elif kind == "core_sell":
                self.core_qty = max(0, self.core_qty - qty)
                if self.core_qty == 0:
                    self.core_bought = False
            elif kind == "scalp_buy":
                self.scalp_qty += qty
                self.scalp_px = int(fill["price"])
                self.scalp_fill_seq = batch["seq"]
            elif kind == "scalp_sell":
                self.scalp_qty = max(0, self.scalp_qty - qty)
                if self.scalp_qty == 0:
                    self.scalp_kind = None

    def _buy(self, state, kind, notional):
        room = state.weight_room(SYMBOL)
        notional = min(notional, state.cash, room)
        if notional < self.min_notional:
            return None
        self.pending = kind
        return [{"side": "buy", "symbol": SYMBOL,
                 "notional_quote_units": notional,
                 "max_slippage_bps": MAX_SLIPPAGE_BPS}]

    def _sell(self, kind, qty):
        if qty <= 0:
            return None
        self.pending = kind
        return [{"side": "sell", "symbol": SYMBOL, "qty": qty,
                 "max_slippage_bps": MAX_SLIPPAGE_BPS}]

    def on_batch(self, state, batch):
        self._apply_fills(batch)
        fresh = None
        for bar in batch["bars"]:
            if bar["symbol"] == SYMBOL:
                fresh = bar
                self.closes.append(int(bar["c"]))
        if state.warming_up or fresh is None:
            return []
        seq = batch["seq"]
        if seq < self.cooldown_until:
            return []
        close = self.closes[-1]

        # Pace bookkeeping: behind the linear path to PACE_TARGET by PACE_BY?
        behind = (self.trades + 2) * PACE_BY < PACE_TARGET * (seq + 1) and seq < PACE_BY
        desperate = ((seq >= 140 and self.trades < 12)
                     or (seq >= 180 and self.trades < 17)
                     or (seq >= 210 and self.trades < 20))

        # 1) Scalp exits.
        if self.scalp_qty > 0 and self.scalp_px > 0:
            if self.scalp_kind == "fill":
                tp, sl, max_hold = FILLER_TP_BPS, FILLER_SL_BPS, FILLER_MAX_HOLD
            else:
                tp, sl, max_hold = SCALP_TP_BPS, SCALP_SL_BPS, SCALP_MAX_HOLD
            if desperate:
                max_hold = min(max_hold, 6)
            elif behind:
                max_hold = min(max_hold, 12)
            held = seq - self.scalp_fill_seq + 1
            gain_bps_num = (close - self.scalp_px) * 10000
            if (gain_bps_num >= tp * self.scalp_px
                    or gain_bps_num <= -sl * self.scalp_px
                    or held >= max_hold):
                # A sell that does not empty the position must be worth at
                # least the minimum notional at the latest close; if this
                # slice is worth less, hold it rather than send a refused order.
                held_pos = state.positions.get(SYMBOL)
                total_qty = held_pos.qty if held_pos is not None else 0
                if (self.scalp_qty >= total_qty
                        or state.value(SYMBOL, self.scalp_qty) >= self.min_notional):
                    return self._sell("scalp_sell", self.scalp_qty) or []
            return []

        # 2) Core buy in the first bars.
        if not self.core_bought and seq >= 2:
            return self._buy(state, "core_buy", self.start_cash * CORE_PCT // 100) or []

        # 3) Cash-starved fallback: sell a small core slice to fund pace trades.
        if (behind or desperate) and state.cash < self.min_notional and self.core_qty > 0:
            # qty worth about 120 USDC at the latest close (quote units -> qty units)
            sym = state.symbols[SYMBOL]
            want = self.start_cash * 12 // 100
            qty = want * 10 ** (sym["qty_scale"] + sym["price_scale"]) // (
                close * 10 ** state.hello["capital"]["quote_scale"])
            return self._sell("core_sell", min(qty, self.core_qty)) or []

        # 4) Dip scalp entry: close at least DIP_BPS below SMA20.
        if len(self.closes) >= 20:
            window_sum = sum(self.closes[-20:])
            # (close - sum/20) / (sum/20) <= -DIP_BPS/10000, cross-multiplied
            if close * 20 * 10000 <= window_sum * (10000 - DIP_BPS):
                orders = self._buy(state, "scalp_buy", self.start_cash * SCALP_PCT // 100)
                if orders:
                    self.scalp_kind = "dip"
                    return orders

        # 5) Pace filler entry.
        if seq >= 30 and (behind or desperate):
            ok = desperate
            if not ok and len(self.closes) >= 10:
                window_sum = sum(self.closes[-10:])
                ok = close * 10 * 10000 <= window_sum * (10000 - FILLER_DIP_BPS)
            if ok:
                orders = self._buy(state, "scalp_buy", self.start_cash * FILLER_NOTIONAL_PCT // 100)
                if orders:
                    self.scalp_kind = "fill"
                    return orders
        return []


_bot = Bot()
makefun_bars.run(_bot.on_batch, on_hello=_bot.on_hello)
