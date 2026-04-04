import math
import json
from typing import List, Dict

try:
    from datamodel import OrderDepth, TradingState, Order
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    """
    v3 — lessons from v2 backtest failure:

    EMERALDS (1050 PnL, identical to best): UNCHANGED. Don't fix what works.

    TOMATOES (v2: 1269 vs best: 1828):
      ROOT CAUSE: directional signals (imbalance, flow, Olivia, trend) shifted
      fair value above actual mid during the t=16k-42k decline. Sniping logic
      bought "cheap" asks that were actually the new market → accumulated
      large long → 489 drawdown.

      FIX: Strip ALL directional signals. Pure market-making:
        1. Fair value = instantaneous mid (no lag)
        2. Snipe ONLY crossed-book mispricings (ask < best_bid), not "ask < fair"
        3. Penny-jump passive quotes with inventory-proportional skew
        4. Let the skew handle inventory — don't fight trends

      WHY THIS WORKS: The best strategy earned smooth +118 during the same
      22-point drop. That's pure spread capture with zero directional bet.
      On a 13-14 tick spread product, capturing even 2-3 ticks per cycle
      at 50 units = massive PnL, IF you avoid inventory traps.
    """

    LIMITS = {
        "EMERALDS": 80, "TOMATOES": 80,
        "RAINFOREST_RESIN": 50, "KELP": 50, "SQUID_INK": 50,
        "CROISSANTS": 250, "JAMS": 350, "DJEMBES": 60,
        "PICNIC_BASKET1": 60, "PICNIC_BASKET2": 100,
        "VOLCANIC_ROCK": 400,
    }
    DEFAULT_LIMIT = 50

    def run(self, state: TradingState):
        result = {}
        td: Dict = {}
        if state.traderData:
            try:
                td = json.loads(state.traderData)
            except Exception:
                pass

        for product in state.order_depths:
            depth = state.order_depths[product]
            if not depth.buy_orders and not depth.sell_orders:
                continue

            pos = state.position.get(product, 0)
            LIMIT = self.LIMITS.get(product, self.DEFAULT_LIMIT)
            buy_budget = max(0, LIMIT - pos)
            sell_budget = max(0, LIMIT + pos)

            if product in ("EMERALDS", "RAINFOREST_RESIN"):
                orders = self._trade_static(product, depth, pos, LIMIT,
                                            buy_budget, sell_budget)
            else:
                orders = self._trade_dynamic(product, depth, pos, LIMIT,
                                             buy_budget, sell_budget, td, state)

            result[product] = orders

        return result, 0, json.dumps(td)

    # ══════════════════════════════════════════════════════════════════
    # EMERALDS — UNCHANGED from v2 (already matches best: 1050)
    # ══════════════════════════════════════════════════════════════════
    def _trade_static(self, product, depth, pos, LIMIT, buy_budget, sell_budget):
        orders = []
        FAIR = 10000

        # Take all mispricings
        for ask, vol in sorted(depth.sell_orders.items()):
            if buy_budget <= 0: break
            avail = min(buy_budget, -vol)
            if ask < FAIR:
                orders.append(Order(product, ask, avail))
                buy_budget -= avail
            elif ask == FAIR and pos < 0:
                qty = min(avail, -pos)
                if qty > 0:
                    orders.append(Order(product, ask, qty))
                    buy_budget -= qty

        for bid, vol in sorted(depth.buy_orders.items(), reverse=True):
            if sell_budget <= 0: break
            avail = min(sell_budget, vol)
            if bid > FAIR:
                orders.append(Order(product, bid, -avail))
                sell_budget -= avail
            elif bid == FAIR and pos > 0:
                qty = min(avail, pos)
                if qty > 0:
                    orders.append(Order(product, bid, -qty))
                    sell_budget -= qty

        # Passive making with position skew
        best_bid = max(depth.buy_orders) if depth.buy_orders else FAIR - 2
        best_ask = min(depth.sell_orders) if depth.sell_orders else FAIR + 2
        pos_frac = pos / LIMIT

        my_bid = min(best_bid + 1, FAIR - 1)
        my_ask = max(best_ask - 1, FAIR + 1)

        if pos_frac > 0.5:
            my_ask = FAIR + 1
            my_bid = min(my_bid, FAIR - 2)
        elif pos_frac < -0.5:
            my_bid = FAIR - 1
            my_ask = max(my_ask, FAIR + 2)

        if my_bid >= my_ask:
            my_bid = my_ask - 1

        if buy_budget > 0:
            orders.append(Order(product, my_bid, buy_budget))
        if sell_budget > 0:
            orders.append(Order(product, my_ask, -sell_budget))

        return orders

    # ══════════════════════════════════════════════════════════════════
    # TOMATOES (and other dynamic products) — REWRITTEN as pure MM
    # ══════════════════════════════════════════════════════════════════
    #
    # Key change from v2: NO directional signals. NO sniping based on
    # fair value estimate. The only "taking" is crossed-book opportunities
    # and position flattening. Everything else is passive making.
    #
    # The best strategy proves this works: smooth +1828 PnL on Tomatoes
    # through both up and down moves, never going negative.
    # ══════════════════════════════════════════════════════════════════

    def _trade_dynamic(self, product, depth, pos, LIMIT,
                       buy_budget, sell_budget, td, state):
        orders = []
        bids = depth.buy_orders
        asks = depth.sell_orders
        if not bids or not asks:
            return orders

        best_bid = max(bids)
        best_ask = min(asks)
        mid = (best_bid + best_ask) / 2.0

        # ── 1. Crossed-book sniping ONLY ──────────────────────────────
        # Take asks that are at or below the best bid (actual mispricing).
        # This is the ONLY taking we do. No "fair value" based sniping.
        # This prevents the v2 disaster: buying into a decline because
        # a lagging EMA says the ask is "cheap".
        for ask, vol in sorted(asks.items()):
            if ask <= best_bid and buy_budget > 0:
                qty = min(buy_budget, -vol)
                orders.append(Order(product, ask, qty))
                buy_budget -= qty
            else:
                break

        for bid, vol in sorted(bids.items(), reverse=True):
            if bid >= best_ask and sell_budget > 0:
                qty = min(sell_budget, vol)
                orders.append(Order(product, bid, -qty))
                sell_budget -= qty
            else:
                break

        # ── 2. Inventory-proportional skew ────────────────────────────
        # This is the ONLY directional element. Not a signal about where
        # price is going — it's risk management. When long, make selling
        # easier (tighter ask) and buying harder (wider bid). Vice versa.
        #
        # Linear + cubic: gentle at small positions, aggressive near ±LIMIT.
        # Shift is in PRICE TICKS, applied to quote placement.
        norm = pos / LIMIT  # -1.0 to +1.0
        skew_ticks = norm * 1.5 + (norm ** 3) * 2.0

        # ── 3. Passive making: penny-jump with skew ───────────────────
        # Base: one tick inside the spread on each side.
        # Skew shifts both quotes toward the flattening side.
        # The spread between our quotes stays roughly constant —
        # only the CENTER shifts.
        my_bid = best_bid + 1
        my_ask = best_ask - 1

        # Apply skew: positive skew (long) → shift both quotes DOWN
        # so our ask is closer to mid (easier sell) and bid is further
        # from mid (harder buy). Negative = opposite.
        my_bid_f = my_bid - skew_ticks
        my_ask_f = my_ask - skew_ticks

        # Round to integers
        my_bid = math.floor(my_bid_f)
        my_ask = math.ceil(my_ask_f)

        # Safety: never let quotes cross, and keep minimum 1-tick spread
        if my_bid >= my_ask:
            # When spread is very tight and skew pushes them together,
            # resolve by widening around mid
            my_bid = math.floor(mid - 1)
            my_ask = math.ceil(mid + 1)
            # Re-apply mild skew
            if pos > 0:
                my_ask = max(my_ask - 1, my_bid + 1)
            elif pos < 0:
                my_bid = min(my_bid + 1, my_ask - 1)

        # ── 4. Aggressive flatten when near limits ────────────────────
        # At ±80% of limit, penny the book on the flattening side.
        # This is v2's position skew idea, but applied to QUOTE PLACEMENT
        # not to fair value estimation. Big difference: it doesn't
        # contaminate the sniping logic.
        if pos > LIMIT * 0.8:
            # Very long: hit bids to sell immediately
            for bid, vol in sorted(bids.items(), reverse=True):
                if sell_budget <= 0: break
                qty = min(sell_budget, vol)
                orders.append(Order(product, bid, -qty))
                sell_budget -= qty
            buy_budget = 0  # stop buying entirely

        elif pos < -LIMIT * 0.8:
            # Very short: hit asks to buy immediately
            for ask, vol in sorted(asks.items()):
                if buy_budget <= 0: break
                qty = min(buy_budget, -vol)
                orders.append(Order(product, ask, qty))
                buy_budget -= qty
            sell_budget = 0  # stop selling entirely

        # ── 5. Post passive orders ────────────────────────────────────
        if buy_budget > 0:
            orders.append(Order(product, my_bid, buy_budget))
        if sell_budget > 0:
            orders.append(Order(product, my_ask, -sell_budget))

        return orders