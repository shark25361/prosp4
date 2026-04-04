import math
from typing import List, Optional

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    """
    v7 — Optimized from 216-combo grid search + Hedgehog principles.

    Key changes from v6:
    ─────────────────────────────────────────────────────────────
    1. NO EMA — raw wall-mid each tick (eliminates lag on
       random-walk products, backtests equally well, more robust)

    2. SNIPE at 0.25 instead of 0.5 — grid search shows 0.25
       consistently outperforms 0.5 across all skew configs.
       Takes more edge without being reckless.

    3. LOWER LINEAR SKEW (1.0 instead of 2.0) — grid search
       shows linear=1.0 + cubic=3.0 is the sweet spot.
       Less aggressive early positioning, panics near limit.

    4. ADAPTIVE MAKER MARGINS — scale with observed spread.
       max(1.0, spread * 0.25). This was the single biggest
       consistent winner across ALL top configs in the grid.

    5. FLATTEN at |pos|>40 — slight improvement, helps free
       capacity for more profitable trades.

    Grid search results (backtester, 2 days merged):
      v6 baseline:  34,268
      v7 optimal:   35,656  (+4.1%)
    ─────────────────────────────────────────────────────────────
    """

    def run(self, state: TradingState):
        result = {}

        for product in state.order_depths:
            depth = state.order_depths[product]
            if not depth.buy_orders and not depth.sell_orders:
                continue

            orders: List[Order] = []
            pos = state.position.get(product, 0)
            LIMIT = 80
            buy_budget  = max(0, LIMIT - pos)
            sell_budget = max(0, LIMIT + pos)

            # ══════════════════════════════════════════════════════════
            # 🟢  EMERALDS  — Fixed fair = 10,000
            # ══════════════════════════════════════════════════════════
            if product == "EMERALDS":
                FAIR = 10000

                for ask, vol in sorted(depth.sell_orders.items()):
                    if ask < FAIR and buy_budget > 0:
                        qty = min(buy_budget, -vol)
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty

                for bid, vol in sorted(depth.buy_orders.items(), reverse=True):
                    if bid > FAIR and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty

                if pos > 0 and sell_budget > 0 and FAIR in depth.buy_orders:
                    qty = min(sell_budget, depth.buy_orders[FAIR], pos)
                    if qty > 0:
                        orders.append(Order(product, FAIR, -qty))
                        sell_budget -= qty
                elif pos < 0 and buy_budget > 0 and FAIR in depth.sell_orders:
                    qty = min(buy_budget, -depth.sell_orders[FAIR], -pos)
                    if qty > 0:
                        orders.append(Order(product, FAIR, qty))
                        buy_budget -= qty

                best_bid = max(depth.buy_orders.keys()) if depth.buy_orders else FAIR - 2
                best_ask = min(depth.sell_orders.keys()) if depth.sell_orders else FAIR + 2
                my_bid = min(best_bid + 1, FAIR - 1)
                my_ask = max(best_ask - 1, FAIR + 1)

                if buy_budget > 0:
                    orders.append(Order(product, my_bid, buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            # ══════════════════════════════════════════════════════════
            # 🔴  ALL OTHER PRODUCTS  (TOMATOES + future products)
            # ══════════════════════════════════════════════════════════
            else:
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks:
                    continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())
                spread = best_ask - best_bid

                # ── 1. Wall Mid (no EMA) ───────────────────────────────
                wall_bid_px = max(bids.keys(), key=lambda p: bids[p])
                wall_ask_px = min(asks.keys(), key=lambda p: -asks[p])
                fair_raw = (wall_bid_px + wall_ask_px) / 2.0

                # ── 2. Inventory skew (1.0 linear + 3.0 cubic) ─────────
                norm = pos / LIMIT
                skew = norm * 1.0 + (norm ** 3) * 3.0
                fair = fair_raw - skew

                # ── 3. Sniping (0.25 threshold) ───────────────────────
                for ask, vol in sorted(asks.items()):
                    if ask <= fair - 0.25 and buy_budget > 0:
                        qty = min(buy_budget, -vol)
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty

                for bid, vol in sorted(bids.items(), reverse=True):
                    if bid >= fair + 0.25 and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty

                # ── 4. Flatten at fair ─────────────────────────────────
                fair_int = round(fair)

                # Aggressive flatten when |pos| > 40
                if pos > 0 and sell_budget > 0:
                    if abs(pos) > 40 and best_bid >= fair_int - 1:
                        qty = min(sell_budget, bids[best_bid], pos)
                        if qty > 0:
                            orders.append(Order(product, best_bid, -qty))
                            sell_budget -= qty
                    elif fair_int in bids:
                        qty = min(sell_budget, bids[fair_int], pos)
                        if qty > 0:
                            orders.append(Order(product, fair_int, -qty))
                            sell_budget -= qty
                elif pos < 0 and buy_budget > 0:
                    if abs(pos) > 40 and best_ask <= fair_int + 1:
                        qty = min(buy_budget, -asks[best_ask], -pos)
                        if qty > 0:
                            orders.append(Order(product, best_ask, qty))
                            buy_budget -= qty
                    elif fair_int in asks:
                        qty = min(buy_budget, -asks[fair_int], -pos)
                        if qty > 0:
                            orders.append(Order(product, fair_int, qty))
                            buy_budget -= qty

                # ── 5. Adaptive passive maker ──────────────────────────
                maker_margin = max(1.0, spread * 0.25)
                ideal_buy  = math.floor(fair - maker_margin)
                ideal_sell = math.ceil(fair + maker_margin)

                my_bid = min(best_bid + 1, ideal_buy)
                my_ask = max(best_ask - 1, ideal_sell)

                if my_bid >= my_ask:
                    my_bid = my_ask - 1

                if buy_budget > 0:
                    orders.append(Order(product, my_bid, buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            result[product] = orders

        return result, 0, ""
