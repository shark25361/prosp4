import math
import json
from typing import List, Dict

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    """
    v5 — back to v2 tomatoes logic which was already near-optimal.
    One surgical change: emeralds snipes with full budget FIRST,
    then passive quotes with whatever remains.

    v2 was earning ~1400 from each product. Top performers earn ~2645
    from emeralds alone. The gap is almost entirely emeralds order priority.

    Everything else kept identical to v2 — wall mid, EMA α=0.35,
    skew against LIMIT=80, pennying, ±1 ideal spread.
    Only proven bugfixes applied (JSON state, ideal_sell corrected).
    """

    ALPHA = 0.35  # Same as v2 after our fix.

    def run(self, state: TradingState):
        result = {}

        # Per-product EMA dict — safe across any number of products.
        ema_map: Dict[str, float] = {}
        if state.traderData:
            try:
                ema_map = json.loads(state.traderData)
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
            # 🟢  EMERALDS — fixed fair = 10,000
            #
            # THE ONE CHANGE FROM v2:
            # Old order: passive quotes first, sniping gets leftovers.
            # New order: snipe with FULL budget, passive gets leftovers.
            #
            # Why this matters: if best ask = 9997 (3 ticks below fair),
            # that is guaranteed risk-free profit of 3 ticks per unit.
            # Passive fills at 9999 earn only 1 tick and are uncertain.
            # Mispricings must always win the budget competition.
            # ══════════════════════════════════════════════════════════
            if product == "EMERALDS":
                FAIR = 10000

                # Step 1: Snipe ALL mispricings with full budget.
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

                # Step 2: Flatten inventory at fair (zero-edge reset).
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

                # Step 3: Passive quotes with whatever budget remains.
                best_bid = max(depth.buy_orders.keys()) if depth.buy_orders else FAIR - 2
                best_ask = min(depth.sell_orders.keys()) if depth.sell_orders else FAIR + 2

                my_bid = min(best_bid + 1, FAIR - 1)
                my_ask = max(best_ask - 1, FAIR + 1)
                if my_bid >= my_ask:
                    my_bid = my_ask - 1

                if buy_budget > 0:
                    orders.append(Order(product, my_bid, buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            # ══════════════════════════════════════════════════════════
            # 🔴  TOMATOES — identical to v2, no new signals
            #
            # Every signal we've tried (imbalance, flow, adaptive spread,
            # SOFT_LIMIT skew) has reduced earn rate vs v2. Thin books
            # don't have enough order flow for these signals to be reliable.
            # v2 logic: wall mid → EMA → skew → penny the book at ±1.
            # ══════════════════════════════════════════════════════════
            else:
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks:
                    continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())

                # Wall mid: deepest levels on each side.
                wall_bid_px = max(bids.keys(), key=lambda p: bids[p])
                wall_ask_px = min(asks.keys(), key=lambda p: -asks[p])
                wall_mid    = (wall_bid_px + wall_ask_px) / 2.0

                # EMA — same α as v2 after fix.
                prev_ema = ema_map.get(product)
                t_ema = (
                    wall_mid if prev_ema is None
                    else wall_mid * self.ALPHA + prev_ema * (1.0 - self.ALPHA)
                )
                ema_map[product] = t_ema

                # Inventory skew — v2's original coefficients against LIMIT.
                # Not against SOFT_LIMIT: that killed fill rate in v4.x.
                norm = pos / LIMIT
                skew = norm * 2.0 + (norm ** 3) * 3.0
                fair = t_ema - skew

                # Sniping — threshold 0 (v2 fix: was 0.5, almost never fired).
                for ask, vol in sorted(asks.items()):
                    if ask <= fair and buy_budget > 0:
                        qty = min(buy_budget, -vol)
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty

                for bid, vol in sorted(bids.items(), reverse=True):
                    if bid >= fair and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty

                # Flatten at fair.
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

                # Passive ±1 — v2's formula, ideal_sell bug fixed.
                # Old: int(fair + 1.0 + 0.99) truncated to fair+1.
                # New: math.ceil(fair + 1.0) = fair+1 for integer fairs,
                #      but correctly rounds up non-integer fairs.
                ideal_buy  = math.floor(fair - 1.0)
                ideal_sell = math.ceil(fair + 1.0)

                my_bid = min(best_bid + 1, ideal_buy)
                my_ask = max(best_ask - 1, ideal_sell)

                if my_bid >= my_ask:
                    my_bid = my_ask - 1

                if buy_budget > 0:
                    orders.append(Order(product, my_bid,  buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            result[product] = orders

        state_out = json.dumps(ema_map)
        return result, 0, state_out