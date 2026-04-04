import math
from typing import List, Optional

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    def run(self, state: TradingState):
        result = {}

        # State: single Tomatoes VWAP-EMA float stored as string.
        # Simple, zero-dependency, minimal latency.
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

            # Hard position caps — enforced before every order batch
            buy_budget  = max(0, LIMIT - pos)
            sell_budget = max(0, LIMIT + pos)

            # ══════════════════════════════════════════════════════════
            # 🟢  EMERALDS  —  Fixed fair = 10,000
            #
            # Strategy: penny the wide market-maker spread (9992/10008)
            # to capture all near-fair flow with maximum queue priority.
            # v6 bug fixed: no zero-profit flatten wasting sell_budget.
            # ══════════════════════════════════════════════════════════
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

                # 3. Close at fair — ONLY when a real counterparty exists.
                #    Earns zero profit but unlocks capacity for 9993/10007 fills.
                #    (v6 posted unconditionally at 10000 — burning budget on a
                #    ghost order that rarely filled and blocked profitable quotes.)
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

                # 4. Passive queue-jumping inside the existing spread.
                #    Market bots hold 9992/10008; we step just inside to be
                #    first filled on any near-fair flow. Hard floor/ceiling
                #    ensures we never quote at or past fair.
                best_bid = max(depth.buy_orders.keys()) if depth.buy_orders else FAIR - 2
                best_ask = min(depth.sell_orders.keys()) if depth.sell_orders else FAIR + 2

                my_bid = min(best_bid + 1, FAIR - 1)   # ≤ 9999, always +edge
                my_ask = max(best_ask - 1, FAIR + 1)   # ≥ 10001, always +edge

                if buy_budget > 0:
                    orders.append(Order(product, my_bid, buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            # ══════════════════════════════════════════════════════════
            # 🔴  TOMATOES  —  VWAP-micro EMA + tight sniping
            #
            # Three design principles for robustness:
            #   (a) Track fair value via DEEP-BOOK VWAP, not just mid.
            #   (b) Snipe AGGRESSIVELY (tight margin) — price dislocations
            #       are the main alpha source; missing them costs PnL.
            #   (c) Skew BOTH fair value AND quotes with a linear+cubic
            #       inventory function that reacts from pos=0, not pos=60.
            # ══════════════════════════════════════════════════════════
            elif product == "TOMATOES":
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks:
                    continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())

                # ── 1. Deep-book VWAP micro-price ────────────────────
                # Weights every visible level by volume.  When the sell
                # side is heavy, micro-price pulls toward bid_vwap
                # (lower) — a natural order-book-imbalance correction.
                total_bid_vol = sum(bids.values())
                total_ask_vol = sum(-v for v in asks.values())
                bid_vwap = (sum(p * v for p, v in bids.items()) / total_bid_vol
                            if total_bid_vol > 0 else best_bid)
                ask_vwap = (sum(p * -v for p, v in asks.items()) / total_ask_vol
                            if total_ask_vol > 0 else best_ask)
                vwap_micro = (bid_vwap * total_ask_vol + ask_vwap * total_bid_vol) / (
                    total_bid_vol + total_ask_vol)

                # ── 2. Single EMA of VWAP micro-price ────────────────
                # α=0.25 ≈ 7-period.  Fast enough to track without
                # following tick-level noise.  One float in state keeps
                # memory overhead and serialisation latency negligible.
                ALPHA = 0.25
                t_ema = (vwap_micro if t_ema is None
                         else vwap_micro * ALPHA + t_ema * (1.0 - ALPHA))
                fair = t_ema

                # ── 3. Linear + cubic inventory skew ─────────────────
                # norm ∈ [-1, 1].  Skew at norm=0.5: 1.0+0.375 = 1.375.
                # At norm=1.0 (limit): 2.0+3.0 = 5.0 ticks.
                # Linear term means every unit of inventory costs us
                # something — we never ignore growing exposure.
                norm = pos / LIMIT
                skew = norm * 2.0 + (norm ** 3) * 3.0
                fair -= skew   # shift fair against current position

                # ── 4. Aggressive taker — tight margin = 0.5 ticks ───
                # Wide dynamic margins (v7) caused us to miss profitable
                # snipes on volatile days.  A tight fixed margin keeps us
                # competitive on any day without overfitting to spread width.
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

                # ── 5. Passive maker — 1-tick margin from skewed fair ─
                # Queue-jump over market bots (best_bid+1 / best_ask-1)
                # but never post closer to fair than our 1-tick edge.
                MAKER = 1.0
                ideal_buy  = math.floor(fair - MAKER)
                ideal_sell = math.ceil(fair + MAKER)

                my_bid = min(best_bid + 1, ideal_buy)
                my_ask = max(best_ask - 1, ideal_sell)

                # Spread inversion guard
                if my_bid >= my_ask:
                    my_bid = my_ask - 1

                if buy_budget > 0:
                    orders.append(Order(product, my_bid, buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            result[product] = orders

        # Persist Tomatoes EMA for next tick
        state_out = str(t_ema) if t_ema is not None else ""
        return result, 0, state_out
