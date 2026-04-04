import math
from typing import List, Optional

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    """
    v16 — True Micro-Price Engine

    Every tweak on the "Wall Mid" concept has degraded performance from v6. 
    The deep analysis shows we actually make money in ALL regimes (both narrow 
    and wide spreads), but we bleed PnL to inventory carry losses.

    Instead of trying to outsmart the bots by hard-coding wall depths or using
    buggy asymmetric fair values, we return to the academic gold standard:
    True Volume-Weighted Micro-Price.

    micro_price = (best_ask * bid_vol + best_bid * ask_vol) / (bid_vol + ask_vol)

    This is superior because it reacts to order book pressure BEFORE the price
    moves. If toxic bots stack the ask side, the micro-price drops near the bid, 
    lowering our fair value and naturally keeping us out of toxic trades without
    us having to hardcode "toxic flow" rules.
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

            # ── EMERALDS: identical to v6 ──────────────────────────────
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

            # ── TOMATOES: Micro-Price Engine ──────────────────────────
            else:
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks:
                    continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())

                # ── 1. True Micro-Price Calculation ────────────────────
                # Use total volume across all visible levels to get
                # a highly accurate measure of market pressure.
                total_bid_vol = sum(bids.values())
                total_ask_vol = sum(abs(v) for v in asks.values())

                if total_bid_vol + total_ask_vol > 0:
                    # The formula inverts the weights: lots of bid volume
                    # pulls the micro-price closer to the best_ask.
                    micro_price = (best_ask * total_bid_vol + best_bid * total_ask_vol) / (total_bid_vol + total_ask_vol)
                else:
                    micro_price = (best_bid + best_ask) / 2.0

                # ── 2. EMA Smoothing ──────────────────────────────────
                # Use a slightly faster EMA (0.3) so we don't trail the
                # true trend as badly as we did with 0.2
                ALPHA = 0.30
                t_ema = (micro_price if t_ema is None
                         else micro_price * ALPHA + t_ema * (1.0 - ALPHA))

                # ── 3. Inventory Skew (Standard v6) ───────────────────
                norm = pos / LIMIT
                skew = norm * 2.0 + (norm ** 3) * 3.0
                fair = t_ema - skew

                # ── 4. Sniping ────────────────────────────────────────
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

                # ── 5. Flatten at fair ────────────────────────────────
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

                # ── 6. Passive maker ──────────────────────────────────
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
