import math

try:
    from datamodel import TradingState, Order
except ImportError:
    from prosperity4bt.datamodel import TradingState, Order


class Trader:
    """
    Round 0 strategy — EMERALDS + TOMATOES

    Based on 39418.json best-result analysis (profit: 2877.875):
      EMERALDS 1050: fixed fair=10000, snipe + passive penny-jump
      TOMATOES 1828: pure spread capture, smooth PnL through 30-pt decline

    Key design:
      - Instantaneous mid as fair value (zero lag, avoids directional traps)
      - Penny-jump passive quotes (wide spread = max profit per fill)
      - Inventory skew (linear + cubic) shifts quotes to flatten position
      - Fair-value based sniping (takes inside-spread mispricings)
      - Aggressive flatten at 80% capacity to prevent limit lockout
    """

    LIMITS = {"EMERALDS": 80, "TOMATOES": 80}

    def run(self, state: TradingState):
        result = {}

        for product in state.order_depths:
            depth = state.order_depths[product]
            if not depth.buy_orders and not depth.sell_orders:
                continue

            pos = state.position.get(product, 0)
            LIMIT = self.LIMITS.get(product, 80)
            buy_budget = max(0, LIMIT - pos)
            sell_budget = max(0, LIMIT + pos)

            if product == "EMERALDS":
                orders = self._trade_emeralds(product, depth, pos, LIMIT,
                                              buy_budget, sell_budget)
            else:
                orders = self._trade_tomatoes(product, depth, pos, LIMIT,
                                              buy_budget, sell_budget)

            result[product] = orders

        return result, 0, ""

    # ══════════════════════════════════════════════════════════════════
    # EMERALDS — Fixed fair value = 10,000
    # Proven: 1050 PnL consistently across all strategy variants.
    # ══════════════════════════════════════════════════════════════════
    def _trade_emeralds(self, product, depth, pos, LIMIT, buy_budget, sell_budget):
        orders = []
        FAIR = 10000

        # ── Snipe mispricings ─────────────────────────────────────────
        for ask, vol in sorted(depth.sell_orders.items()):
            if buy_budget <= 0:
                break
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
            if sell_budget <= 0:
                break
            avail = min(sell_budget, vol)
            if bid > FAIR:
                orders.append(Order(product, bid, -avail))
                sell_budget -= avail
            elif bid == FAIR and pos > 0:
                qty = min(avail, pos)
                if qty > 0:
                    orders.append(Order(product, bid, -qty))
                    sell_budget -= qty

        # ── Passive making with position skew ─────────────────────────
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
    # TOMATOES — Dynamic market-making
    #
    # Market characteristics (from round0 data):
    #   - Spread: ~13 ticks avg (wide, great for MM)
    #   - Mid range: 4946-5011 (mean-reverts within 60-tick band)
    #   - Market trades: at book edges (mid +/- 6.5-7), ~42 per 100k ts
    #   - Two-level book: bid1/bid2 and ask1/ask2, roughly symmetric
    #
    # Strategy:
    #   1. Fair value = instantaneous mid (no lag, no directional traps)
    #   2. Inventory skew shifts fair to encourage flattening
    #   3. Snipe inside-spread mispricings (ask < fair, bid > fair)
    #   4. Penny-jump passive quotes capture spread via market trades
    #   5. Aggressive flatten at 80% capacity
    # ══════════════════════════════════════════════════════════════════
    def _trade_tomatoes(self, product, depth, pos, LIMIT, buy_budget, sell_budget):
        orders = []
        bids = depth.buy_orders
        asks = depth.sell_orders
        if not bids or not asks:
            return orders

        best_bid = max(bids)
        best_ask = min(asks)
        mid = (best_bid + best_ask) / 2.0

        # ── 1. Inventory skew ─────────────────────────────────────────
        # Light linear + heavy cubic: nearly flat at small positions,
        # aggressive near LIMIT. Grid-searched optimal: 0.5/4.0.
        # When long: fair shifts DOWN -> harder to buy, easier to sell.
        # When short: fair shifts UP -> harder to sell, easier to buy.
        norm = pos / LIMIT  # -1.0 to +1.0
        skew = norm * 0.5 + (norm ** 3) * 4.0
        fair = mid - skew

        # ── 2. Sniping: take inside-spread mispricings ───────────────
        # Buy any ask below skewed fair, sell any bid above it.
        # The skew protects against accumulation during trends:
        # when already long, fair is lower -> less likely to buy more.
        for ask, vol in sorted(asks.items()):
            if ask < fair and buy_budget > 0:
                qty = min(buy_budget, -vol)
                orders.append(Order(product, ask, qty))
                buy_budget -= qty
            else:
                break

        for bid, vol in sorted(bids.items(), reverse=True):
            if bid > fair and sell_budget > 0:
                qty = min(sell_budget, vol)
                orders.append(Order(product, bid, -qty))
                sell_budget -= qty
            else:
                break

        # ── 3. Aggressive flatten near limits ─────────────────────────
        # At 60% of limit, hit the book to reduce position immediately.
        # Kill budget on the risky side to prevent further growth.
        # Grid search showed 0.60 beats 0.80 by ~900 profit.
        if pos > LIMIT * 0.6:
            for bid, vol in sorted(bids.items(), reverse=True):
                if sell_budget <= 0:
                    break
                qty = min(sell_budget, vol)
                orders.append(Order(product, bid, -qty))
                sell_budget -= qty
            buy_budget = 0

        elif pos < -LIMIT * 0.6:
            for ask, vol in sorted(asks.items()):
                if buy_budget <= 0:
                    break
                qty = min(buy_budget, -vol)
                orders.append(Order(product, ask, qty))
                buy_budget -= qty
            sell_budget = 0

        # ── 4. Passive making: penny-jump with skew ──────────────────
        # Base: one tick inside the book on each side.
        # Skew shifts both quotes toward the flattening side.
        #
        # Why penny-jump (wide quotes) not tight quotes at fair +/- 1?
        #   Market trades happen at book edges (mid +/- 7). Both wide and
        #   tight quotes match the same market trades, but wide quotes
        #   earn more per fill (we buy at 5000 not 5005, sell at 5012
        #   not 5007). The spread per round trip is the PnL driver.
        my_bid = best_bid + 1
        my_ask = best_ask - 1

        # Apply skew: positive skew (long) -> both quotes shift DOWN
        my_bid_f = my_bid - skew
        my_ask_f = my_ask - skew

        my_bid = math.floor(my_bid_f)
        my_ask = math.ceil(my_ask_f)

        # Safety: never let quotes cross
        if my_bid >= my_ask:
            my_bid = math.floor(mid - 1)
            my_ask = math.ceil(mid + 1)
            if pos > 0:
                my_ask = max(my_ask - 1, my_bid + 1)
            elif pos < 0:
                my_bid = min(my_bid + 1, my_ask - 1)

        if buy_budget > 0:
            orders.append(Order(product, my_bid, buy_budget))
        if sell_budget > 0:
            orders.append(Order(product, my_ask, -sell_budget))

        return orders
