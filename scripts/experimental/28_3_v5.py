import math
from typing import List, Optional, Dict

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    def run(self, state: TradingState):
        result = {}

        # State: comma-separated "PRODUCT:ema" pairs for all non-Emeralds products
        ema_map: Dict[str, float] = {}
        if state.traderData:
            try:
                for entry in state.traderData.split(","):
                    if ":" in entry:
                        k, v = entry.split(":", 1)
                        ema_map[k.strip()] = float(v.strip())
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
            # 🟢  EMERALDS  —  Fixed fair = 10,000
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

                # Close at fair only when real counterparty volume exists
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
            # 🔴  ALL OTHER PRODUCTS  (TOMATOES + any new round product)
            #
            # Applies the proven 25396-style market-making to EVERY
            # non-Emeralds product in the order book.  This means if
            # the competition unlocks a new product mid-round, we
            # immediately start earning on it with zero code changes.
            #
            # Fair value: top-of-book micro-price EMA.
            # Inventory:  linear + cubic skew for fast cycling.
            # Sniping:    tight 0.5-tick threshold.
            # Making:     1-tick margin, penny the market bots.
            # ══════════════════════════════════════════════════════════
            else:
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks:
                    continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())

                # Top-of-book micro-price
                sorted_bids = sorted(bids.items(), reverse=True)
                sorted_asks = sorted(asks.items())
                top_bid_px, top_bid_vol = sorted_bids[0]
                top_ask_px, top_ask_vol = sorted_asks[0]
                top_ask_vol = -top_ask_vol

                micro = ((top_bid_px * top_ask_vol + top_ask_px * top_bid_vol)
                         / (top_bid_vol + top_ask_vol))

                # EMA per product (α = 0.20)
                prev_ema = ema_map.get(product)
                ema = micro if prev_ema is None else micro * 0.20 + prev_ema * 0.80
                ema_map[product] = ema

                # Linear + cubic inventory skew
                norm = pos / LIMIT
                skew = norm * 2.0 + (norm ** 3) * 3.0
                fair = ema - skew

                # Sniping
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

                # Passive maker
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

        # Persist all EMAs as "PRODUCT:value,PRODUCT:value,..."
        state_out = ",".join(f"{k}:{v}" for k, v in ema_map.items())
        return result, 0, state_out
