import math
from typing import List, Optional

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    def run(self, state: TradingState):
        result = {}

        t_ema: Optional[float] = None
        if state.traderData:
            try:
                t_ema = float(state.traderData)
            except Exception:
                pass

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
            #
            # "Wall Mid" inspired fair value (Frankfurt Hedgehogs, 2nd
            # place globally in Prosperity 3):
            #
            # Instead of micro-price or mid-price, find the DEEPEST
            # liquidity levels on each side ("walls") and average them.
            # Market maker bots quote at rounded offsets from the true
            # price — the wall levels are the most stable estimate of
            # fair value, resistant to thin-book noise.
            #
            # If no clear wall exists (all levels have similar volume),
            # fall back to volume-weighted mid.
            # ══════════════════════════════════════════════════════════
            else:
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks:
                    continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())

                # ── 1. Wall Mid calculation ───────────────────────────
                # Find the price level with the deepest volume on each
                # side.  These "walls" are market-maker quotes that
                # bracket the true price.
                wall_bid_px = max(bids.keys(), key=lambda p: bids[p])
                wall_ask_px = min(asks.keys(), key=lambda p: -asks[p])  # most neg = deepest
                wall_mid = (wall_bid_px + wall_ask_px) / 2.0

                # ── 2. EMA of Wall Mid (α = 0.20) ────────────────────
                ALPHA = 0.20
                t_ema = (wall_mid if t_ema is None
                         else wall_mid * ALPHA + t_ema * (1.0 - ALPHA))

                # ── 3. Inventory skew ─────────────────────────────────
                # Linear (2.0) + cubic (3.0): reacts from pos=0,
                # panics near limit. Simple, proven, robust.
                norm = pos / LIMIT
                skew = norm * 2.0 + (norm ** 3) * 3.0
                fair = t_ema - skew

                # ── 4. Sniping (tight 0.5 threshold) ─────────────────
                for ask, vol in sorted(asks.items()):
                    if ask <= fair - 0.5 and buy_budget > 0:
                        qty = min(buy_budget, -vol)
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty

                for bid, vol in sorted(bids.items(), reverse=True):
                    if bid >= fair + 0.5 and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty

                # ── 5. Flatten at fair (zero-edge inventory reset) ────
                # Same principle as EMERALDS: if we have inventory and
                # someone is quoting at our fair value, close at zero
                # profit to free up capacity for profitable passive fills.
                fair_int = round(fair)
                if pos > 0 and sell_budget > 0 and fair_int in bids:
                    qty = min(sell_budget, bids[fair_int], pos)
                    if qty > 0:
                        orders.append(Order(product, fair_int, -qty))
                        sell_budget -= qty
                elif pos < 0 and buy_budget > 0 and fair_int in asks:
                    qty = min(buy_budget, -asks[fair_int], -pos)
                    if qty > 0:
                        orders.append(Order(product, fair_int, qty))
                        buy_budget -= qty

                # ── 6. Passive maker (penny the book) ─────────────────
                ideal_buy  = int(fair - 1.0)
                ideal_sell = int(fair + 1.0 + 0.99)

                my_bid = min(best_bid + 1, ideal_buy)
                my_ask = max(best_ask - 1, ideal_sell)

                if my_bid >= my_ask:
                    my_bid = my_ask - 1

                if buy_budget > 0:
                    orders.append(Order(product, my_bid, buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            result[product] = orders

        state_out = str(t_ema) if t_ema is not None else ""
        return result, 0, state_out