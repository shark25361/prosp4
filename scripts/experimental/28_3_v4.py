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

        for product in ["EMERALDS", "TOMATOES"]:
            if product not in state.order_depths:
                continue

            depth = state.order_depths[product]
            orders: List[Order] = []
            pos = state.position.get(product, 0)
            LIMIT = 80
            buy_budget  = max(0, LIMIT - pos)
            sell_budget = max(0, LIMIT + pos)

            # ══════════════════════════════════════════════════════
            # 🟢  EMERALDS  — unchanged from proven v3 structure
            # ══════════════════════════════════════════════════════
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

            # ══════════════════════════════════════════════════════
            # 🔴  TOMATOES  — Asymmetric inventory skew
            #
            # Core idea: symmetric skew (same shift on bid AND ask)
            # hurts fill rate. When LONG, we should push the ASK   
            # down hard (clear fast) while keeping the BID near
            # fair (stay open to future cheap buys).
            # When SHORT, mirror: push BID up, keep ASK near fair.
            #
            # This maximises inventory cycling speed → more round
            # trips → more total PnL, without changing edge per fill.
            # ══════════════════════════════════════════════════════
            elif product == "TOMATOES":
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks:
                    continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())

                # 1. Top-of-book micro-price (proven in 25396)
                sorted_bids = sorted(bids.items(), reverse=True)
                sorted_asks = sorted(asks.items())
                top_bid_px, top_bid_vol = sorted_bids[0]
                top_ask_px, top_ask_vol = sorted_asks[0]
                top_ask_vol = -top_ask_vol

                micro = ((top_bid_px * top_ask_vol + top_ask_px * top_bid_vol)
                         / (top_bid_vol + top_ask_vol))

                # 2. Adaptive EMA: speeds up when market moves away from EMA
                #    to avoid stale fair value estimates during fast moves.
                if t_ema is None:
                    t_ema = micro
                else:
                    deviation = abs(micro - t_ema)
                    alpha = min(0.50, 0.20 + deviation * 0.02)
                    t_ema = micro * alpha + t_ema * (1.0 - alpha)

                ema = t_ema
                norm = pos / LIMIT  # ∈ [-1, 1]

                # 3. Asymmetric inventory skew
                # Base magnitude: same linear+cubic as v3
                base = norm * 2.0 + (norm ** 3) * 3.0   # ∈ [-5, 5]

                # When LONG (norm > 0):
                #   - push ask_fair DOWN harder  → cheaper ask → faster selling
                #   - push bid_fair DOWN less    → stay near fair for buying
                # When SHORT (norm < 0):
                #   - mirror: push bid_fair UP harder, ask_fair UP less
                if norm >= 0:
                    fair_for_ask = ema - base * 1.5   # more aggressive sell
                    fair_for_bid = ema - base * 0.5   # less aggressive on bid
                else:
                    fair_for_ask = ema - base * 0.5   # less aggressive on ask
                    fair_for_bid = ema - base * 1.5   # more aggressive buy

                # 4. Sniping — use average fair for taker decisions
                fair_mid = (fair_for_bid + fair_for_ask) / 2.0
                TAKER = 0.5

                for ask, vol in sorted(asks.items()):
                    if ask <= fair_mid - TAKER and buy_budget > 0:
                        qty = min(buy_budget, -vol)
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty

                for bid, vol in sorted(bids.items(), reverse=True):
                    if bid >= fair_mid + TAKER and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty

                # 5. Passive quotes using asymmetric fair values
                ideal_buy  = int(fair_for_bid - 1.0)
                ideal_sell = int(fair_for_ask + 1.0 + 0.99)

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
