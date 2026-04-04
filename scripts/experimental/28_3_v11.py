import math
from typing import List, Optional

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    """
    v11 — Avellaneda-Stoikov Optimal Market Making

    Completely different philosophy from v6's heuristic approach.
    Instead of fixed sniping/pennying, we compute the OPTIMAL
    bid and ask prices from the A-S model:

      reservation_price = mid - q * gamma * sigma^2 * T
      optimal_spread = gamma * sigma^2 * T + (2/gamma) * ln(1 + gamma/k)
      bid = reservation_price - spread/2
      ask = reservation_price + spread/2

    Key differences from v6:
    1. SPREAD NARROWS as session progresses (T → 0)
       Early: wide spread → cautious
       Late: tight spread → extract maximum PnL

    2. INVENTORY PENALTY is proportional to volatility
       High vol + big position → aggressive flattening
       Low vol + big position → can afford to hold

    3. NO ARTIFICIAL THRESHOLDS (no 0.5 snipe, no ±1 maker margin)
       Everything is derived from the model

    4. POSITION LIMIT AWARENESS
       gamma increases as we approach limits
    """

    def run(self, state: TradingState):
        result = {}

        # ── Parse state: [ema, prev_mid, vol_sum, vol_count] ───────
        t_ema = None
        prev_mid = None
        vol_sum = 0.0
        vol_count = 0

        if state.traderData:
            try:
                parts = state.traderData.split(",")
                if len(parts) >= 4:
                    t_ema = float(parts[0])
                    prev_mid = float(parts[1])
                    vol_sum = float(parts[2])
                    vol_count = int(parts[3])
            except Exception:
                pass

        for product in state.order_depths:
            depth = state.order_depths[product]
            if not depth.buy_orders and not depth.sell_orders:
                continue

            orders: List[Order] = []
            pos = state.position.get(product, 0)
            LIMIT = 80
            buy_budget = max(0, LIMIT - pos)
            sell_budget = max(0, LIMIT + pos)

            # ══════════════════════════════════════════════════════════
            # 🟢  EMERALDS  — Keep v6 logic (it works well)
            # ══════════════════════════════════════════════════════════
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

            # ══════════════════════════════════════════════════════════
            # 🔴  TOMATOES  —  Avellaneda-Stoikov
            # ══════════════════════════════════════════════════════════
            else:
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks:
                    continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())

                # ── Mid price (same wall-mid as v6) ────────────────────
                wall_bid_px = max(bids.keys(), key=lambda p: bids[p])
                wall_ask_px = min(asks.keys(), key=lambda p: -asks[p])
                mid = (wall_bid_px + wall_ask_px) / 2.0

                # ── Running volatility estimate ────────────────────────
                if prev_mid is not None:
                    delta = mid - prev_mid
                    vol_sum += delta * delta
                    vol_count += 1

                # sigma^2 = average squared return
                # Use a floor to prevent division issues
                sigma_sq = max(1.0, vol_sum / max(1, vol_count))

                # ── Time remaining ─────────────────────────────────────
                # Official: 200000 timestamps, backtester: ~100000
                # Use conservative estimate
                ts = state.timestamp
                T_total = 200000.0
                T = max(0.001, (T_total - ts) / T_total)

                # ── Risk aversion (gamma) ──────────────────────────────
                # Base gamma: balances edge vs fills
                # Increases near position limits for safety
                pos_frac = abs(pos) / LIMIT
                gamma = 0.05 + 0.15 * pos_frac  # 0.05 base, up to 0.20 at limit

                # ── A-S Reservation Price ──────────────────────────────
                # The key equation: adjusts mid based on inventory risk
                q = pos / LIMIT  # normalized position [-1, 1]
                reservation = mid - q * gamma * sigma_sq * T * LIMIT

                # ── A-S Optimal Spread ─────────────────────────────────
                # k = order arrival intensity (higher = more fills expected)
                k = 0.5
                ln_term = math.log(1.0 + gamma / k) if gamma / k > 0 else 0
                spread = gamma * sigma_sq * T + (2.0 / gamma) * ln_term

                # Clamp spread to reasonable range
                spread = max(2.0, min(spread, 14.0))

                half_spread = spread / 2.0

                # ── Optimal bid and ask ────────────────────────────────
                opt_bid = reservation - half_spread
                opt_ask = reservation + half_spread

                # ── 1. TAKE: aggressively buy/sell inside our optimal ──
                for ask, vol in sorted(asks.items()):
                    if ask < opt_bid and buy_budget > 0:
                        qty = min(buy_budget, -vol)
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty

                for bid, vol in sorted(bids.items(), reverse=True):
                    if bid > opt_ask and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty

                # ── 2. FLATTEN at mid when inventory is high ───────────
                mid_int = round(mid)
                if abs(pos) > 40:
                    if pos > 0 and sell_budget > 0:
                        # Sell at mid or best available near mid
                        if mid_int in bids:
                            qty = min(sell_budget, bids[mid_int], pos)
                            if qty > 0:
                                orders.append(Order(product, mid_int, -qty))
                                sell_budget -= qty
                        elif best_bid >= mid_int - 1:
                            qty = min(sell_budget, bids[best_bid], pos)
                            if qty > 0:
                                orders.append(Order(product, best_bid, -qty))
                                sell_budget -= qty
                    elif pos < 0 and buy_budget > 0:
                        if mid_int in asks:
                            qty = min(buy_budget, -asks[mid_int], -pos)
                            if qty > 0:
                                orders.append(Order(product, mid_int, qty))
                                buy_budget -= qty
                        elif best_ask <= mid_int + 1:
                            qty = min(buy_budget, -asks[best_ask], -pos)
                            if qty > 0:
                                orders.append(Order(product, best_ask, qty))
                                buy_budget -= qty

                # ── 3. POST passive at optimal levels ──────────────────
                my_bid = int(opt_bid)
                my_ask = int(opt_ask + 0.99)

                # Don't cross our own spread
                if my_bid >= my_ask:
                    my_bid = my_ask - 1

                # Don't post outside the current book
                my_bid = min(my_bid, best_bid + 1)
                my_ask = max(my_ask, best_ask - 1)

                if my_bid >= my_ask:
                    my_bid = my_ask - 1

                if buy_budget > 0:
                    orders.append(Order(product, my_bid, buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            result[product] = orders

        # ── Serialize state ────────────────────────────────────────────
        state_out = f"{t_ema if t_ema else mid},{mid},{vol_sum},{vol_count}"
        return result, 0, state_out
