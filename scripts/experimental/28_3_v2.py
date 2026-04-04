import math
from typing import List, Optional

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    def run(self, state: TradingState):
        result = {}

        # ── State: single Tomatoes EMA, stored as plain float string ──────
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
            # 🟢  EMERALDS  —  Proven structure, no changes
            # ══════════════════════════════════════════════════════════════
            if product == "EMERALDS":
                FAIR = 10000

                # 1. Snipe sub/super-fair orders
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

                # 2. Close at fair — only if real counterparty volume exists there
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

                # 3. Passive penny quoting — first in queue behind market bots
                best_bid = max(depth.buy_orders.keys()) if depth.buy_orders else FAIR - 2
                best_ask = min(depth.sell_orders.keys()) if depth.sell_orders else FAIR + 2

                my_bid = min(best_bid + 1, FAIR - 1)
                my_ask = max(best_ask - 1, FAIR + 1)

                if buy_budget > 0:
                    orders.append(Order(product, my_bid, buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            # ══════════════════════════════════════════════════════════════
            # 🔴  TOMATOES  —  Confidence-adaptive market making
            #
            # Key principle: our EMA is a LAGGED fair value estimate.
            # When the market price is FAR from our EMA, our estimate is
            # stale and we should widen margins to avoid adverse selection.
            # When the market is near our EMA, we are well-calibrated and
            # can tighten margins to capture more volume.
            # This adapts to any market regime without manual tuning.
            # ══════════════════════════════════════════════════════════════
            elif product == "TOMATOES":
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks:
                    continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())

                # ── 1. Deep-book VWAP micro-price ─────────────────────────
                # Weights all book levels by volume — naturally incorporates
                # order-book imbalance (seller-heavy book → price pulls lower).
                total_bid_vol = sum(bids.values())
                total_ask_vol = sum(-v for v in asks.values())
                bid_vwap = (sum(p * v for p, v in bids.items()) / total_bid_vol
                            if total_bid_vol > 0 else best_bid)
                ask_vwap = (sum(p * -v for p, v in asks.items()) / total_ask_vol
                            if total_ask_vol > 0 else best_ask)
                vwap_micro = (bid_vwap * total_ask_vol + ask_vwap * total_bid_vol) / (
                    total_bid_vol + total_ask_vol)

                # ── 2. EMA (α = 0.20, ≈ 9-period) ────────────────────────
                # Matches v6's speed but uses the superior VWAP micro-price.
                ALPHA = 0.20
                t_ema = (vwap_micro if t_ema is None
                         else vwap_micro * ALPHA + t_ema * (1.0 - ALPHA))

                # ── 3. Confidence-scaled margins ───────────────────────────
                # deviation = how far the current market is from our EMA.
                # Large deviation → EMA is stale → we have low confidence
                #   in fair value → widen margins to reduce adverse selection.
                # Small deviation → EMA tracks well → tighten to earn more.
                #
                # This auto-adapts to ANY day's volatility without hardcoding
                # a spread-specific parameter.
                deviation   = abs(vwap_micro - t_ema)
                conf_scale  = 1.0 + min(2.0, deviation * 0.4)   # 1.0 – 3.0×
                TAKER = max(0.6, 0.6 * conf_scale)              # 0.6 – 1.8 ticks
                MAKER = max(1.0, 1.0 * conf_scale)              # 1.0 – 3.0 ticks

                # ── 4. Linear + cubic inventory skew ───────────────────────
                # Linear term reacts from pos = 0 (every unit costs something).
                # Cubic term amplifies the penalty near the position limit.
                # Together: smooth, graduated response over the full range.
                norm = pos / LIMIT                          # ∈ [-1, 1]
                skew = norm * 2.0 + (norm ** 3) * 3.0      # ∈ [-5, 5] ticks
                fair = t_ema - skew

                # ── 5. Hard inventory gates ────────────────────────────────
                # When inventory is extreme, the skew alone may not be enough
                # to prevent further accumulation before the next fill.
                # These gates hard-block new same-direction exposure above 70.
                if pos > 70:
                    buy_budget = 0      # absolutely no more longs
                elif pos > 50:
                    buy_budget = buy_budget // 2   # halve new-long budget

                if pos < -70:
                    sell_budget = 0     # absolutely no more shorts
                elif pos < -50:
                    sell_budget = sell_budget // 2

                # ── 6. Sniping — confidence-gated ─────────────────────────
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

                # ── 7. Passive maker quotes ────────────────────────────────
                ideal_buy  = math.floor(fair - MAKER)
                ideal_sell = math.ceil(fair + MAKER)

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
