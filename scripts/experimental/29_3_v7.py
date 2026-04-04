import math
import json
from typing import List, Dict

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    # ── Tunable parameters ────────────────────────────────────────────

    ALPHA           = 0.35  # EMA smoothing.

    IMBALANCE_SCALE = 0.0   # Disabled — thin book = noise.
    FLOW_SCALE      = 0.8   # Trade flow directional signal.

    MIN_SPREAD      = 2
    MAX_SPREAD      = 5

    SKEW_LINEAR     = 2.0
    SKEW_CUBIC      = 3.0

    # v4 lesson: SOFT_LIMIT=25 was too aggressive — skew hit max intensity
    # at pos=25, making our quotes so wide nobody filled us and PnL
    # rate collapsed 40%. Sweet spot is ~50: early enough to avoid the
    # ±80 wall, late enough to still accumulate inventory and earn spread.
    SOFT_LIMIT      = 50

    def run(self, state: TradingState):
        result = {}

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

            orders = []
            pos = state.position.get(product, 0)
            LIMIT = 80
            buy_budget  = max(0, LIMIT - pos)
            sell_budget = max(0, LIMIT + pos)

            # ══════════════════════════════════════════════════════════
            # 🟢  EMERALDS — fixed fair = 10,000
            # ══════════════════════════════════════════════════════════
            if product == "EMERALDS":
                FAIR = 10000

                # Snipe first with full budget — confirmed free profit
                # always beats probabilistic passive fills.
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

                # Flatten at fair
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

                # Passive with remaining budget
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
            # 🔴  TOMATOES + future volatile products
            # ══════════════════════════════════════════════════════════
            else:
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks:
                    continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())

                # ── 1. Wall mid EMA ───────────────────────────────────
                wall_bid_px = max(bids.keys(), key=lambda p: bids[p])
                wall_ask_px = min(asks.keys(), key=lambda p: -asks[p])
                wall_mid    = (wall_bid_px + wall_ask_px) / 2.0

                prev_ema = ema_map.get(product)
                t_ema = (
                    wall_mid if prev_ema is None
                    else wall_mid * self.ALPHA + prev_ema * (1.0 - self.ALPHA)
                )
                ema_map[product] = t_ema

                # ── 2. Trade flow + realized vol ──────────────────────
                recent_trades = state.market_trades.get(product, [])
                flow_signal  = 0.0
                realized_vol = 2.0

                if recent_trades:
                    buy_flow  = sum( t.quantity for t in recent_trades if t.quantity > 0)
                    sell_flow = sum(-t.quantity for t in recent_trades if t.quantity < 0)
                    flow_total = buy_flow + sell_flow
                    if flow_total > 0:
                        flow_imb    = (buy_flow - sell_flow) / flow_total
                        flow_signal = flow_imb * self.FLOW_SCALE

                    if len(recent_trades) >= 2:
                        prices = [t.price for t in recent_trades]
                        diffs  = [abs(prices[i] - prices[i-1]) for i in range(1, len(prices))]
                        realized_vol = max(1.5, sum(diffs) / len(diffs))

                # ── 3. Fair value ─────────────────────────────────────
                fair_raw = t_ema + flow_signal

                # ── 4. Inventory skew ─────────────────────────────────
                # norm against SOFT_LIMIT=50: skew hits full intensity
                # at pos=50 (not 80). Clamped so it stays constant
                # beyond 50 — doesn't explode, just stays firm.
                norm = max(-1.0, min(1.0, pos / self.SOFT_LIMIT))
                skew = norm * self.SKEW_LINEAR + (norm ** 3) * self.SKEW_CUBIC
                fair = fair_raw - skew

                # ── 5. Adaptive spread ────────────────────────────────
                spread = max(self.MIN_SPREAD,
                             min(self.MAX_SPREAD, round(realized_vol)))

                # ── 6. Sniping ────────────────────────────────────────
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

                # ── 7. Flatten at fair ────────────────────────────────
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

                # ── 8. Passive maker ──────────────────────────────────
                # Restore pennying (v4 lesson): on a thin book, posting
                # at ideal_buy without the best_bid+1 cap sometimes
                # queues us behind existing orders, killing fill rate.
                # Penny the book to get queue priority, but cap at ideal
                # so we never post far from fair value.
                ideal_buy  = math.floor(fair - spread)
                ideal_sell = math.ceil(fair + spread)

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