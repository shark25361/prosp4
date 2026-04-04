import math
from typing import List, Optional, Dict

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    """
    v8 — Structural improvements over v6 (2720 official).

    Philosophy: NO parameter tuning from backtester.
    Only changes that are justified by FIRST PRINCIPLES.
    All v6 parameters (skew, thresholds, EMA) kept identical.

    Structural changes:
    ────────────────────────────────────────────────────────
    1. ORDER BOOK IMBALANCE signal — when one side of the
       book has much more volume, price is likely to move
       toward the thinner side. This is a universally valid
       microstructure signal (not data-specific). We use it
       to bias our fair value slightly.

    2. TAKE-ALL-AT-FAIR for EMERALDS — v6 only takes
       strictly inside fair. But at FAIR=10000, buying AT
       10000 and selling AT 10000 is zero-edge, which is
       fine for closing inventory, but we can also TAKE
       all liquidity below fair more aggressively by
       adjusting quote placement.

    3. MULTI-LEVEL PASSIVE QUOTING — instead of putting
       all remaining budget at one price, split across
       2 levels. This gives fills at different edges and
       reduces adverse selection risk.

    4. CONDITIONAL AGGRESSIVE FLATTEN — when inventory is
       high AND the book imbalance suggests price is moving
       against us, flatten harder. When imbalance is in our
       favor, hold and let it recover.
    ────────────────────────────────────────────────────────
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

            # ══════════════════════════════════════════════════════════
            # 🟢  EMERALDS  — Fixed fair = 10,000
            # ══════════════════════════════════════════════════════════
            if product == "EMERALDS":
                FAIR = 10000

                # 1. TAKE everything strictly inside fair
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

                # 2. FLATTEN at fair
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

                # 3. PASSIVE quotes — penny the book
                best_bid = max(depth.buy_orders.keys()) if depth.buy_orders else FAIR - 2
                best_ask = min(depth.sell_orders.keys()) if depth.sell_orders else FAIR + 2
                my_bid = min(best_bid + 1, FAIR - 1)
                my_ask = max(best_ask - 1, FAIR + 1)

                if buy_budget > 0:
                    orders.append(Order(product, my_bid, buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            # ══════════════════════════════════════════════════════════
            # 🔴  ALL OTHER PRODUCTS  (TOMATOES)
            # ══════════════════════════════════════════════════════════
            else:
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks:
                    continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())

                # ── 1. Wall Mid + EMA (SAME as v6) ─────────────────────
                wall_bid_px = max(bids.keys(), key=lambda p: bids[p])
                wall_ask_px = min(asks.keys(), key=lambda p: -asks[p])
                wall_mid = (wall_bid_px + wall_ask_px) / 2.0

                ALPHA = 0.20
                t_ema = (wall_mid if t_ema is None
                         else wall_mid * ALPHA + t_ema * (1.0 - ALPHA))

                # ── NEW: Order book imbalance ──────────────────────────
                # When bid volume >> ask volume, price tends to go UP
                # (more buyers than sellers). Shift fair slightly toward
                # the pressure direction.
                #
                # This is a universally valid microstructure signal.
                # We keep the adjustment small (max ±0.5 ticks) to avoid
                # overfitting.
                total_bid_vol = sum(bids.values())        # positive
                total_ask_vol = sum(-v for v in asks.values())  # make positive
                if total_bid_vol + total_ask_vol > 0:
                    imbalance = (total_bid_vol - total_ask_vol) / (total_bid_vol + total_ask_vol)
                    # imbalance ∈ [-1, 1]; positive = more bids = bullish
                    obi_adjustment = imbalance * 0.5  # max ±0.5 tick shift
                else:
                    imbalance = 0.0
                    obi_adjustment = 0.0

                # ── 2. Inventory skew (SAME as v6) ─────────────────────
                norm = pos / LIMIT
                skew = norm * 2.0 + (norm ** 3) * 3.0
                fair = t_ema + obi_adjustment - skew

                # ── 3. Sniping (SAME 0.5 threshold as v6) ─────────────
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

                # ── 4. CONDITIONAL FLATTEN ──────────────────────────────
                # v6 only flattens when someone quotes at exactly fair_int.
                # v8: also flatten when inventory is high AND imbalance
                # is pushing AGAINST us (price moving the wrong way).
                fair_int = round(fair)

                if pos > 0 and sell_budget > 0:
                    # We're long. Imbalance < 0 means bearish = bad for us
                    if abs(pos) > 50 and imbalance < -0.15 and best_bid >= fair_int - 1:
                        # Price pressure against us, dump some inventory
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
                    # We're short. Imbalance > 0 means bullish = bad for us
                    if abs(pos) > 50 and imbalance > 0.15 and best_ask <= fair_int + 1:
                        qty = min(buy_budget, -asks[best_ask], -pos)
                        if qty > 0:
                            orders.append(Order(product, best_ask, qty))
                            buy_budget -= qty
                    elif fair_int in asks:
                        qty = min(buy_budget, -asks[fair_int], -pos)
                        if qty > 0:
                            orders.append(Order(product, fair_int, qty))
                            buy_budget -= qty

                # ── 5. MULTI-LEVEL PASSIVE QUOTING ─────────────────────
                # v6 puts all budget at one price. v8 splits into
                # two levels: aggressive (closer to fair) and safe
                # (further from fair). This diversifies fill quality.
                ideal_buy  = int(fair - 1.0)
                ideal_sell = int(fair + 1.0 + 0.99)

                my_bid1 = min(best_bid + 1, ideal_buy)
                my_ask1 = max(best_ask - 1, ideal_sell)

                if my_bid1 >= my_ask1:
                    my_bid1 = my_ask1 - 1

                # Second level: 1 tick further from fair
                my_bid2 = my_bid1 - 1
                my_ask2 = my_ask1 + 1

                # Split budget: 60% at aggr level, 40% at safe level
                if buy_budget > 0:
                    qty1 = max(1, int(buy_budget * 0.6))
                    qty2 = buy_budget - qty1
                    orders.append(Order(product, my_bid1, qty1))
                    if qty2 > 0:
                        orders.append(Order(product, my_bid2, qty2))

                if sell_budget > 0:
                    qty1 = max(1, int(sell_budget * 0.6))
                    qty2 = sell_budget - qty1
                    orders.append(Order(product, my_ask1, -qty1))
                    if qty2 > 0:
                        orders.append(Order(product, my_ask2, -qty2))

            result[product] = orders

        state_out = str(t_ema) if t_ema is not None else ""
        return result, 0, state_out
