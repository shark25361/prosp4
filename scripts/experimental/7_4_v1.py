import math
import json
from typing import List, Optional, Dict

from datamodel import OrderDepth, TradingState, Order
class Trader:
    def run(self, state: TradingState):
        result = {}

        # ── State deserialization ─────────────────────────────────────
        # FIX 1: Store per-product EMA in a dict, not a single float.
        # A single float silently corrupts when >1 volatile product exists.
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
            # 🟢  EMERALDS  — Fixed fair = 10,000
            # ══════════════════════════════════════════════════════════
            if product == "EMERALDS":
                FAIR = 10000

                # Snipe: buy anything below fair, sell anything above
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

                # Flatten inventory at fair (zero-edge reset)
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

                # FIX: guard against crossed passive quotes
                if my_bid >= my_ask:
                    my_bid = my_ask - 1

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

                # ── 1. Wall Mid ───────────────────────────────────────
                wall_bid_px = max(bids.keys(), key=lambda p: bids[p])
                wall_ask_px = min(asks.keys(), key=lambda p: -asks[p])
                wall_mid = (wall_bid_px + wall_ask_px) / 2.0

                # ── 2. VWAP from recent market trades ─────────────────
                # Blend wall_mid with a short VWAP from observed trades.
                # Trade history is free signal — top performers use it.
                # We weight VWAP at 30%, wall_mid at 70% to stay stable.
                vwap: Optional[float] = None
                recent_trades = state.market_trades.get(product, [])
                if recent_trades:
                    total_vol  = sum(abs(t.quantity) for t in recent_trades)
                    total_notl = sum(t.price * abs(t.quantity) for t in recent_trades)
                    if total_vol > 0:
                        vwap = total_notl / total_vol

                blended_mid = (
                    wall_mid * 0.70 + vwap * 0.30
                    if vwap is not None
                    else wall_mid
                )

                # ── 3. EMA of blended mid ─────────────────────────────
                # FIX 2: α raised from 0.20 → 0.35.
                # 0.20 was too sluggish for volatile tomatoes — fair price
                # lagged shocks by ~10 ticks. 0.35 halves that lag.
                # Adaptive alpha: when mid diverges from EMA by more
                # than ~3 ticks, the EMA is stale (regime shift).
                # Speed up to catch the move, then slow back down.
                BASE_ALPHA = 0.25
                prev_ema = ema_map.get(product)
                if prev_ema is not None:
                    deviation = abs(blended_mid - prev_ema)
                    if deviation > 3.0:
                        ALPHA = min(0.6, BASE_ALPHA + (deviation - 3.0) * 0.1)
                    else:
                        ALPHA = BASE_ALPHA
                else:
                    ALPHA = BASE_ALPHA
                t_ema = (
                    blended_mid if prev_ema is None
                    else blended_mid * ALPHA + prev_ema * (1.0 - ALPHA)
                )
                ema_map[product] = t_ema

                # ── 4. Inventory skew ─────────────────────────────────
                # Reduced from 2.0/3.0 to 1.0/1.5 — hold positions
                # longer. TOMATOES mean-reverts, so patience pays.
                # v4's defensive features (adaptive EMA, stress spread,
                # position clamp) protect against the downside.
                norm = pos / LIMIT
                skew = norm * 1 + (norm ** 3) * 2 + norm ** 4
                fair = t_ema - skew

                # Hard position clamp — stop adding to position past ±50
                POS_CLAMP = 50

                # ── 5. Sniping ────────────────────────────────────────
                # FIX 3: threshold dropped from 0.5 → 0.
                # With integer prices, 0.5 meant we needed a 1-tick edge
                # before sniping. With a lagging EMA that often undershot,
                # this almost never fired. Snipe at or below fair now.
                for ask, vol in sorted(asks.items()):
                    if ask <= fair and buy_budget > 0 and pos < POS_CLAMP:
                        qty = min(buy_budget, -vol)
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty

                for bid, vol in sorted(bids.items(), reverse=True):
                    if bid >= fair and sell_budget > 0 and pos > -POS_CLAMP:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty

                # ── 6. Flatten at fair ────────────────────────────────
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

                # ── 7. Passive maker — dynamic spread ─────────────────
                base_spread = 2.0
                price_vs_pos = 0
                if prev_ema is not None:
                    price_vs_pos = blended_mid - prev_ema
                stressed = (
                    (norm > 0.4 and price_vs_pos < -1.0) or
                    (norm < -0.4 and price_vs_pos > 1.0)
                )
                spread = base_spread + (1.0 if stressed else 0.0)

                ideal_buy  = math.floor(fair - spread)
                ideal_sell = math.ceil(fair + spread)

                my_bid = min(best_bid + 1, ideal_buy)
                my_ask = max(best_ask - 1, ideal_sell)

                if my_bid >= my_ask:
                    my_bid = my_ask - 1

                # ── Position clamp ────────────────────────────────────
                # When |pos| > 50, STOP quoting the side that digs
                # deeper. Prevents the -60/-70 trap.
                post_bid = buy_budget > 0 and pos < POS_CLAMP
                post_ask = sell_budget > 0 and pos > -POS_CLAMP

                if post_bid:
                    orders.append(Order(product, my_bid, buy_budget))
                if post_ask:
                    orders.append(Order(product, my_ask, -sell_budget))

            result[product] = orders

        # ── State serialization ───────────────────────────────────────
        # Persist the full EMA map as JSON so each product's EMA survives
        # across ticks without bleeding into other products.
        state_out = json.dumps(ema_map)
        return result, 0, state_out