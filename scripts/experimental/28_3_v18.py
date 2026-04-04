import math
from typing import List, Optional

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    """
    v18 — The "Small Clip" Market Maker

    Diagnosis: The reason we suffer massive carry losses on the official evaluation
    data is NOT because our fair value prediction is wrong. It's because we
    expose our entire remaining limits (up to 80 inventory) via resting orders
    on every single tick. 
    
    When an informed bot sweeps the book, they take our entire 80 volume.
    Then the price drifts heavily against us, causing massive -PnL hits.
    
    Solution:
    1. We restore the True Mid-Price Engine (symmetric, unbiased).
    2. We restrict all passive (Maker) quotes to a maximum size of 20 (similar
       to the competition's native MM algorithms).
    3. We still allow aggressive (Taker) snipes up to our full budget limit,
       because when we are the aggressor, we select the timing.
    """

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

            # ── EMERALDS: ─────────────────────────────────────────────
            if product == "EMERALDS":
                FAIR = 10000

                # Aggressive sizing: up to full budget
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

                # Passive sizing: Restrict to 20 for Emeralds too
                if buy_budget > 0:
                    orders.append(Order(product, my_bid, min(buy_budget, 20)))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -min(sell_budget, 20)))

            # ── TOMATOES: ─────────────────────────────────────────────
            else:
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks:
                    continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())

                # Unbiased, robust mid price
                mid_price = (best_bid + best_ask) / 2.0

                ALPHA = 0.20
                t_ema = (mid_price if t_ema is None
                         else mid_price * ALPHA + t_ema * (1.0 - ALPHA))

                norm = pos / LIMIT
                skew = norm * 2.0 + (norm ** 3) * 3.0
                fair = t_ema - skew

                # Aggressive Sniping: Full Budget Allowed
                for ask, vol in sorted(asks.items()):
                    if ask <= fair - 0.5 and buy_budget > 0:
                        qty = min(buy_budget, -abs(vol))
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty

                for bid, vol in sorted(bids.items(), reverse=True):
                    if bid >= fair + 0.5 and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty

                # Flattening at Fair: Full Budget Allowed
                fair_int = round(fair)
                if pos > 0 and sell_budget > 0 and fair_int in bids:
                    qty = min(sell_budget, bids[fair_int], pos)
                    if qty > 0:
                        orders.append(Order(product, fair_int, -qty))
                        sell_budget -= qty
                elif pos < 0 and buy_budget > 0 and fair_int in asks:
                    qty = min(buy_budget, -abs(asks[fair_int]), -pos)
                    if qty > 0:
                        orders.append(Order(product, fair_int, qty))
                        buy_budget -= qty

                # Passive Maker: RESTRICT CLIP SIZE TO 20
                ideal_buy  = int(fair - 1.0)
                ideal_sell = int(fair + 1.0 + 0.99)

                my_bid = min(best_bid + 1, ideal_buy)
                my_ask = max(best_ask - 1, ideal_sell)

                if my_bid >= my_ask:
                    my_bid = my_ask - 1

                # Cap the maximum liquidity we provide defensively
                CLIP_SIZE = 20

                if buy_budget > 0:
                    orders.append(Order(product, my_bid, min(buy_budget, CLIP_SIZE)))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -min(sell_budget, CLIP_SIZE)))

            result[product] = orders

        state_out = str(t_ema) if t_ema is not None else ""
        return result, 0, state_out
