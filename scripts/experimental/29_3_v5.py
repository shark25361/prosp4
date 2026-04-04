import math
import json
from typing import List, Optional, Dict

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


# ══════════════════════════════════════════════════════════════════════════════
#  WHAT THIS STRATEGY DOES — READ BEFORE TOUCHING ANYTHING
#
#  EMERALDS (fair = 10 000, known, fixed):
#    The only money here is: (a) sniping mispricings, (b) posting tight passive
#    quotes and getting filled when someone else crosses. The entire game is
#    inventory management — you MUST return to zero. Every tick you hold ±N
#    units is a tick of risk with zero expected reward.
#
#    Key insight: quote SIZE must shrink as |pos| grows. At pos=+70 you have
#    almost no room to buy more, but v1 kept posting buy 10 into a wall. Worse,
#    it posted sell 10 at 10001 — which is fine — but also buy 10 at 9999 when
#    already long. That just digs the hole deeper.
#
#  TOMATOES (fair = EMA of book mid, volatile):
#    Two separate alpha sources:
#      (a) Passive spread-capture: post at fair ± spread, collect when price
#          mean-reverts. This ONLY works if fair is accurate. If fair lags by
#          3 ticks you're posting on the wrong side of every move.
#      (b) Sniping: take when someone prices below our fair. ONLY profitable
#          if we require genuine edge (≥1 tick) before taking — otherwise we're
#          just paying the spread for nothing.
#
#    Key insight: ALPHA=0.35 means the EMA has a half-life of ~1.6 ticks. That
#    is not smoothing — it is a noisy version of the current price. The EMA
#    should smooth over ~10-20 ticks (ALPHA ≈ 0.07-0.15). We use 0.12.
#
#    Key insight: wall_mid (deepest level) is the STALEST estimate of fair
#    value. Deepest levels move last. We use a VWAP of the top 3 levels on
#    each side — much more responsive to where the real market is.
#
# ══════════════════════════════════════════════════════════════════════════════


class Trader:

    # ── EMERALDS ──────────────────────────────────────────────────────────────
    E_FAIR          = 10_000
    # Snipe condition: ask must be STRICTLY below fair, bid STRICTLY above.
    # v1 used ask < FAIR which misses ask=9999 (it IS < 10000, so this is fine).
    # The real fix is on the bid side: bid > FAIR misses bid=10001. Fixed below.

    E_SOFT_LIMIT    = 50     # Above this abs(pos), start reducing quote SIZE.
    E_HARD_LIMIT    = 65     # Above this abs(pos), stop quoting the ADDING side.
                             # Adding side = the side that would increase |pos|.
                             # e.g. pos=+70 → stop posting bids (would go longer).

    # ── TOMATOES ─────────────────────────────────────────────────────────────
    ALPHA           = 0.12   # EMA smoothing. Half-life ≈ 5-6 ticks. [0.08–0.18]
                             # Lower than v1's 0.35 — we want real smoothing.

    VWAP_W          = 0.30   # Weight of trade VWAP in blended mid. 0 = book only.

    MIN_SPREAD      = 1      # Never quote tighter than this (calm markets).
    MAX_SPREAD      = 4      # Never quote wider than this (chaotic markets).
                             # Spread is set to max(1, round(ewma_vol)).

    VOL_ALPHA       = 0.20   # EWMA for realized vol (spread sizing). Persistent.
    VOL_FALLBACK    = 1.5    # Fallback vol when no trade history exists.

    SNIPE_EDGE      = 1      # Ticks of edge required before sniping.
                             # ask <= fair - 1 before we buy aggressively.
                             # Prevents zero-edge takes that just pay the spread.

    SNIPE_CAP       = 20     # Max units to snipe per side per tick.
                             # Keeps passive quoting as the primary PnL source.

    SKEW_LIN        = 1.5    # Fair-value shift per unit of norm=pos/LIMIT.
    SKEW_CAP        = 2.5    # Hard cap on skew in ticks. Prevents wild quotes
                             # near ±LIMIT (v1's cubic hit 4.7 ticks at pos=78).


    def run(self, state: TradingState):
        result = {}

        # ── State: { product: ema, "v_{product}": ewma_vol } ─────────────────
        ema_map: Dict[str, float] = {}
        vol_map: Dict[str, float] = {}

        if state.traderData:
            try:
                raw = json.loads(state.traderData)
                for k, v in raw.items():
                    if k.startswith("v_"):
                        vol_map[k[2:]] = v
                    else:
                        ema_map[k] = v
            except Exception:
                pass

        for product in state.order_depths:
            depth = state.order_depths[product]
            bids  = depth.buy_orders   # { price: +volume }
            asks  = depth.sell_orders  # { price: -volume }

            if not bids or not asks:
                continue

            orders: List[Order] = []
            pos         = state.position.get(product, 0)
            LIMIT       = 80
            buy_cap     = max(0, LIMIT - pos)   # units we can still buy
            sell_cap    = max(0, LIMIT + pos)   # units we can still sell

            best_bid    = max(bids.keys())
            best_ask    = min(asks.keys())

            # ════════════════════════════════════════════════════════════════
            # 🟢  EMERALDS
            # ════════════════════════════════════════════════════════════════
            if product == "EMERALDS":
                F = self.E_FAIR

                # ── Step 1: Snipe all genuine mispricings ─────────────────
                # Buy every ask that is strictly below fair (≤ 9999).
                # Sell every bid that is strictly above fair (≥ 10001).
                # These are risk-free: we know fair exactly.
                for px, vol in sorted(asks.items()):
                    if px < F and buy_cap > 0:
                        qty = min(buy_cap, -vol)
                        orders.append(Order(product, px, qty))
                        buy_cap -= qty

                for px, vol in sorted(bids.items(), reverse=True):
                    if px > F and sell_cap > 0:
                        qty = min(sell_cap, vol)
                        orders.append(Order(product, px, -qty))
                        sell_cap -= qty

                # ── Step 2: Soft inventory unwind at fair ─────────────────
                # If someone is willing to trade AT 10000, use it to flatten.
                # This is zero-edge but reduces risk exposure.
                if pos > 0 and sell_cap > 0 and F in bids:
                    qty = min(sell_cap, bids[F], pos)
                    if qty > 0:
                        orders.append(Order(product, F, -qty))
                        sell_cap -= qty
                elif pos < 0 and buy_cap > 0 and F in asks:
                    qty = min(buy_cap, -asks[F], -pos)
                    if qty > 0:
                        orders.append(Order(product, F, qty))
                        buy_cap -= qty

                # ── Step 3: Passive quoting with position awareness ────────
                # Target: post at 9999 / 10001 (inside the spread whenever
                # the spread is wider than 1). Penny the book if it's tighter.
                #
                # Inventory rules:
                #   abs(pos) > E_HARD_LIMIT → stop quoting the adding side.
                #   abs(pos) > E_SOFT_LIMIT → scale down the adding-side size.
                #
                # "Adding side" = the side that would increase |pos|.
                #   pos > 0 → adding side = bids (would make us longer).
                #   pos < 0 → adding side = asks (would make us shorter).

                my_bid_px = min(best_bid + 1, F - 1)
                my_ask_px = max(best_ask - 1, F + 1)

                if my_bid_px >= my_ask_px:
                    my_bid_px = my_ask_px - 1

                # Compute effective sizes
                norm = pos / LIMIT   # ∈ (-1, 1)

                # Adding-side decay: full size at soft limit, zero at hard limit.
                def decayed_size(budget: int, abs_norm: float) -> int:
                    if abs_norm <= self.E_SOFT_LIMIT / LIMIT:
                        return budget
                    if abs_norm >= self.E_HARD_LIMIT / LIMIT:
                        return 0
                    # linear decay between soft and hard
                    t = (abs_norm - self.E_SOFT_LIMIT / LIMIT) / (
                        (self.E_HARD_LIMIT - self.E_SOFT_LIMIT) / LIMIT
                    )
                    return max(0, math.floor(budget * (1.0 - t)))

                abs_norm = abs(norm)

                if pos >= 0:
                    # Long or flat: adding side = bids → decay bid size
                    bid_size  = decayed_size(buy_cap, abs_norm)
                    ask_size  = sell_cap
                else:
                    # Short: adding side = asks → decay ask size
                    bid_size  = buy_cap
                    ask_size  = decayed_size(sell_cap, abs_norm)

                if bid_size > 0:
                    orders.append(Order(product, my_bid_px,  bid_size))
                if ask_size > 0:
                    orders.append(Order(product, my_ask_px, -ask_size))

            # ════════════════════════════════════════════════════════════════
            # 🔴  TOMATOES (and any future volatile product)
            # ════════════════════════════════════════════════════════════════
            else:
                # ── Step 1: Fair value ────────────────────────────────────
                # VWAP of top-3 book levels each side.
                # Much better than best-mid (noisy) or wall-mid (stale).
                def book_vwap(levels: dict, n: int = 3, top: bool = True) -> float:
                    items = sorted(levels.items(), reverse=top)[:n]
                    tv    = sum(abs(v) for _, v in items)
                    return (sum(p * abs(v) for p, v in items) / tv
                            if tv > 0 else items[0][0])

                book_mid = (book_vwap(bids, 3, True) + book_vwap(asks, 3, False)) / 2.0

                # Blend with trade VWAP when available.
                recent  = state.market_trades.get(product, [])
                t_vwap: Optional[float] = None
                if recent:
                    tv = sum(abs(t.quantity) for t in recent)
                    if tv > 0:
                        t_vwap = sum(t.price * abs(t.quantity) for t in recent) / tv

                raw_mid = (
                    book_mid * (1 - self.VWAP_W) + t_vwap * self.VWAP_W
                    if t_vwap is not None else book_mid
                )

                # EMA smoothing — ALPHA=0.12 gives ~5-tick half-life.
                prev = ema_map.get(product)
                ema  = raw_mid if prev is None else (
                    raw_mid * self.ALPHA + prev * (1.0 - self.ALPHA)
                )
                ema_map[product] = ema

                # Book-imbalance nudge.
                # If bids outweigh asks → price likely to tick up → raise fair.
                bid_vol   = sum(bids.values())
                ask_vol   = sum(-v for v in asks.values())
                total_vol = bid_vol + ask_vol
                imb       = (bid_vol - ask_vol) / total_vol if total_vol > 0 else 0.0
                # imb ∈ [-1, +1]. Nudge fair by up to 1 tick.
                fair_raw  = ema + imb * 0.8

                # ── Step 2: EWMA realized vol → spread ───────────────────
                prev_vol = vol_map.get(product, self.VOL_FALLBACK)
                if recent and len(recent) >= 2:
                    prices  = [t.price for t in recent]
                    diffs   = [abs(prices[i] - prices[i-1]) for i in range(1, len(prices))]
                    s_vol   = sum(diffs) / len(diffs)
                    ewma_v  = s_vol * self.VOL_ALPHA + prev_vol * (1.0 - self.VOL_ALPHA)
                else:
                    ewma_v  = prev_vol
                vol_map[product] = ewma_v

                spread = max(self.MIN_SPREAD, min(self.MAX_SPREAD, round(ewma_v)))

                # ── Step 3: Inventory skew (capped) ──────────────────────
                # Shift fair DOWN when long (makes us quote lower → faster unwind).
                # Shift fair UP when short.
                # Linear only — cubic blows up near limits.
                norm     = pos / LIMIT
                skew     = max(-self.SKEW_CAP, min(self.SKEW_CAP, norm * self.SKEW_LIN))
                fair     = fair_raw - skew

                # ── Step 4: Sniping (capped, edge-gated) ─────────────────
                # Buy if ask is genuinely cheap vs fair (≥ SNIPE_EDGE tick edge).
                # Sell if bid is genuinely rich vs fair.
                # Cap at SNIPE_CAP to preserve budget for passive quoting.
                sniped_buy = sniped_sell = 0

                for px, vol in sorted(asks.items()):
                    if px <= fair - self.SNIPE_EDGE and sniped_buy < self.SNIPE_CAP and buy_cap > 0:
                        qty = min(buy_cap, self.SNIPE_CAP - sniped_buy, -vol)
                        orders.append(Order(product, px, qty))
                        buy_cap     -= qty
                        sniped_buy  += qty

                for px, vol in sorted(bids.items(), reverse=True):
                    if px >= fair + self.SNIPE_EDGE and sniped_sell < self.SNIPE_CAP and sell_cap > 0:
                        qty = min(sell_cap, self.SNIPE_CAP - sniped_sell, vol)
                        orders.append(Order(product, px, -qty))
                        sell_cap    -= qty
                        sniped_sell += qty

                # ── Step 5: Soft flatten at fair (zero-edge inventory reset) ─
                fair_int = round(fair)
                if pos > 0 and sell_cap > 0 and fair_int in bids:
                    qty = min(sell_cap, bids[fair_int], pos)
                    if qty > 0:
                        orders.append(Order(product, fair_int, -qty))
                        sell_cap -= qty
                elif pos < 0 and buy_cap > 0 and fair_int in asks:
                    qty = min(buy_cap, -asks[fair_int], -pos)
                    if qty > 0:
                        orders.append(Order(product, fair_int, qty))
                        buy_cap -= qty

                # ── Step 6: Passive maker quotes ─────────────────────────
                # Post at fair ± spread. If the book is already inside our
                # ideal spread, penny the book instead (join the inside).
                # This maximises queue priority without sacrificing edge.
                ideal_bid = math.floor(fair - spread)
                ideal_ask = math.ceil(fair  + spread)

                my_bid = min(best_bid + 1, ideal_bid)
                my_ask = max(best_ask - 1, ideal_ask)

                # Hard guard: quotes must never cross.
                if my_bid >= my_ask:
                    my_bid = my_ask - 1

                if buy_cap > 0:
                    orders.append(Order(product, my_bid,  buy_cap))
                if sell_cap > 0:
                    orders.append(Order(product, my_ask, -sell_cap))

            result[product] = orders

        # ── Serialize state ────────────────────────────────────────────────────
        out: Dict[str, float] = dict(ema_map)
        for p, v in vol_map.items():
            out[f"v_{p}"] = v

        return result, 0, json.dumps(out)