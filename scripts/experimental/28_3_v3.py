import math
from typing import List, Optional

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    def run(self, state: TradingState):
        result = {}

        # State: Tomatoes EMA as plain float string (zero overhead)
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

            # ══════════════════════════════════════════════════════════════
            # 🟢  EMERALDS  —  Fixed fair = 10,000
            #
            # Based on the proven 25396 structure but with one fix:
            # the "close at fair" step that only fires when real
            # counterparty volume exists at 10000, avoiding the v6 bug
            # of burning sell_budget on a ghost order at fair.
            # ══════════════════════════════════════════════════════════════
            if product == "EMERALDS":
                FAIR = 10000

                # 1. Snipe any ask strictly below fair
                for ask, vol in sorted(depth.sell_orders.items()):
                    if ask < FAIR and buy_budget > 0:
                        qty = min(buy_budget, -vol)
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty

                # 2. Snipe any bid strictly above fair
                for bid, vol in sorted(depth.buy_orders.items(), reverse=True):
                    if bid > FAIR and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty

                # 3. Close at fair — gated on real book volume at 10000.
                #    Earns zero but frees budget for the profitable 9999/10001
                #    passive quotes. Unlike v6, we never burn budget posting
                #    at fair when nobody is there to trade against us.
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

                # 4. Passive queue-jumping — penny the 9992/10008 market bots
                best_bid = max(depth.buy_orders.keys()) if depth.buy_orders else FAIR - 2
                best_ask = min(depth.sell_orders.keys()) if depth.sell_orders else FAIR + 2

                my_bid = min(best_bid + 1, FAIR - 1)   # hard cap: ≤ 9999
                my_ask = max(best_ask - 1, FAIR + 1)   # hard floor: ≥ 10001

                if buy_budget > 0:
                    orders.append(Order(product, my_bid, buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            # ══════════════════════════════════════════════════════════════
            # 🔴  TOMATOES  —  Top-of-book micro-price + linear+cubic skew
            #
            # Core insight: the standard top-of-book micro-price formula is
            # cleaner and more stable than deep-book VWAP because it uses
            # ONLY immediately executable level-1 liquidity — no stale
            # resting orders from deeper levels pollute the estimate.
            #
            # Formula: mid = (P_ask*V_bid + P_bid*V_ask) / (V_bid + V_ask)
            # When bids are larger → mid pulls toward ask (bullish pressure)
            # When asks are larger → mid pulls toward bid (bearish pressure)
            # ══════════════════════════════════════════════════════════════
            elif product == "TOMATOES":
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks:
                    continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())

                # ── 1. Top-of-book micro-price ─────────────────────────────
                sorted_bids = sorted(bids.items(), reverse=True)
                sorted_asks = sorted(asks.items())
                top_bid_px, top_bid_vol = sorted_bids[0]
                top_ask_px, top_ask_vol = sorted_asks[0]
                top_ask_vol = -top_ask_vol   # sell volumes are stored negative

                micro = ((top_bid_px * top_ask_vol + top_ask_px * top_bid_vol)
                         / (top_bid_vol + top_ask_vol))

                # ── 2. EMA (α = 0.20, ≈ 9-period) ─────────────────────────
                ALPHA = 0.20
                t_ema = (micro if t_ema is None
                         else micro * ALPHA + t_ema * (1.0 - ALPHA))

                # ── 3. Linear + cubic inventory skew ──────────────────────
                # Linear (2.0): continuous pressure from pos = 0 onward.
                # Cubic (3.0): hard panic near the position limit.
                # Together this is strictly stronger than 25396's pure
                # linear (3.0) skew while preserving its clean gradient.
                norm = pos / LIMIT                         # ∈ [-1, 1]
                skew = norm * 2.0 + (norm ** 3) * 3.0    # ∈ [-5, 5] ticks
                fair = t_ema - skew

                # ── 4. Aggressive sniping (tight margin = 0.5) ────────────
                TAKER = 0.5
                for ask, vol in sorted(asks.items()):
                    if ask <= fair - TAKER and buy_budget > 0:
                        qty = min(buy_budget, -vol)
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty

                for bid, vol in sorted(bids.items(), reverse=True):
                    if bid >= fair + TAKER and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty

                # ── 5. Passive maker quotes (1-tick margin) ───────────────
                # int(fair + 0.99) acts as math.ceil for non-integer fairs,
                # consistent with the proven 25396 implementation.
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
