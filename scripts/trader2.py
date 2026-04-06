import math
import json
from typing import List, Optional, Dict

from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    def run(self, state: TradingState):
        result = {}

        # ── State deserialization ─────────────────────────────────────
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
            # 🟢  EMERALDS  — Pegged at 10,000
            #     σ = 1.03, spread avg 15.7, autocorr -0.48
            #     The spread is 15x the volatility — almost all fills
            #     are profitable. Quote as tight as possible.
            # ══════════════════════════════════════════════════════════
            if product == "EMERALDS":
                FAIR = 10000

                # ── Take: grab everything mispriced ──────────────────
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

                # ── Flatten at fair ──────────────────────────────────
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

                # ── Make: tight quotes at FAIR ± 1 ───────────────────
                # With 15.7 avg spread and σ=1.03, ±1 is safe and
                # maximizes fill probability. The book is wide so
                # we're almost always best-bid/best-ask at ±1.
                best_bid = max(depth.buy_orders.keys()) if depth.buy_orders else FAIR - 2
                best_ask = min(depth.sell_orders.keys()) if depth.sell_orders else FAIR + 2

                # Penny the book but never cross fair
                my_bid = min(best_bid + 1, FAIR - 1)
                my_ask = max(best_ask - 1, FAIR + 1)

                if my_bid >= my_ask:
                    my_bid = my_ask - 1

                # Inventory-aware sizing: lean heavier on the
                # side that flattens position
                norm = pos / LIMIT
                bid_frac = max(0.2, 1.0 - norm)   # less buying when long
                ask_frac = max(0.2, 1.0 + norm)   # less selling when short
                # Normalize so total doesn't exceed budget
                bid_qty = min(buy_budget, max(1, int(buy_budget * min(1.0, bid_frac))))
                ask_qty = min(sell_budget, max(1, int(sell_budget * min(1.0, ask_frac))))

                if bid_qty > 0:
                    orders.append(Order(product, my_bid, bid_qty))
                if ask_qty > 0:
                    orders.append(Order(product, my_ask, -ask_qty))

            # ══════════════════════════════════════════════════════════
            # 🔴  TOMATOES  — Not pegged, mean ~5008, range 4988–5036
            #     σ = 1.35, spread avg 13.1, autocorr -0.43
            #     Spread is ~10x vol → very favorable for MM.
            #     Moderate mean reversion → EMA is the right tool,
            #     but alpha must be calibrated to the autocorrelation.
            # ══════════════════════════════════════════════════════════
            else:
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks:
                    continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())
                raw_mid  = (best_bid + best_ask) / 2.0

                # ── 1. Fair value: EMA tuned for autocorr ─────────────
                # With autocorr = -0.43, prices mean-revert moderately.
                # A low alpha (slow EMA) gives a stable fair that
                # doesn't chase the oscillations — exactly what you
                # want for fading mean reversion.
                #
                # α ≈ 0.15 gives half-life ~4.3 ticks, which smooths
                # the ±1.35 per-tick noise while tracking the slow
                # drift across the 4988–5036 range.
                ALPHA = 0.15
                prev_ema = ema_map.get(product)
                fair_ema = (
                    raw_mid if prev_ema is None
                    else raw_mid * ALPHA + prev_ema * (1.0 - ALPHA)
                )
                ema_map[product] = fair_ema

                # ── 2. Inventory skew ─────────────────────────────────
                # Gentle linear skew. With 13-tick spreads and 1.35 σ,
                # inventory risk is low — don't distort fair too much.
                norm = pos / LIMIT
                skew = norm * 1.5
                fair = fair_ema - skew

                # ── 3. Take: snipe mispriced levels ──────────────────
                # With such wide spreads, anything meaningfully below
                # fair is a gift. Threshold = 1 tick of edge minimum.
                for ask, vol in sorted(asks.items()):
                    if ask < fair - 1.0 and buy_budget > 0:
                        qty = min(buy_budget, -vol)
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty

                for bid, vol in sorted(bids.items(), reverse=True):
                    if bid > fair + 1.0 and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty

                # ── 4. Flatten at fair ────────────────────────────────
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

                # ── 5. Make: tight quotes to maximize fills ──────────
                # The key insight: spread (13) >> σ (1.35).
                # Adverse selection is negligible. Quote ±1 from fair
                # to be best-in-book and capture fills.
                #
                # With mean reversion, being filled on both sides is
                # the goal — you earn the spread as price oscillates.
                ideal_buy  = math.floor(fair - 1.0)
                ideal_sell = math.ceil(fair + 1.0)

                # Penny the book for queue priority, but stay
                # within ±1 of fair
                my_bid = max(ideal_buy, best_bid + 1)
                my_ask = min(ideal_sell, best_ask - 1)

                # Fallback: if pennying takes us past fair, clamp
                my_bid = min(my_bid, math.floor(fair - 0.5))
                my_ask = max(my_ask, math.ceil(fair + 0.5))

                # Never cross
                if my_bid >= my_ask:
                    my_ask = my_bid + 1

                # Inventory-aware sizing on passive quotes
                # When long: full size on sell, reduced on buy
                # When short: full size on buy, reduced on sell
                # Near flat: full both sides
                if norm > 0.3:
                    bid_qty = max(1, int(buy_budget * 0.3))
                    ask_qty = sell_budget
                elif norm < -0.3:
                    bid_qty = buy_budget
                    ask_qty = max(1, int(sell_budget * 0.3))
                else:
                    bid_qty = buy_budget
                    ask_qty = sell_budget

                if bid_qty > 0:
                    orders.append(Order(product, my_bid, bid_qty))
                if ask_qty > 0:
                    orders.append(Order(product, my_ask, -ask_qty))

            result[product] = orders

        # ── State serialization ───────────────────────────────────────
        state_out = json.dumps(ema_map)
        return result, 0, state_out