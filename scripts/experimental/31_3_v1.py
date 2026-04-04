import math
import json
from typing import List, Optional, Dict, Any

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    # ── Tunable parameters ────────────────────────────────────────────
    # All knobs in one place. Tweak from backtest results.

    ALPHA = 0.40            # EMA smoothing. Raised from 0.30 → 0.40 so
                            # volatile Tomatoes track faster.

    IMBALANCE_SCALE = 1.5   # Book-imbalance → fair-value shift.

    FLOW_SCALE = 1.0        # Trade-flow → fair-value shift.

    MIN_SPREAD = 1          # Tightest passive quote offset (calm).
    MAX_SPREAD = 4          # Widest passive quote offset (chaotic).

    SNIPE_RESERVE = 15      # Units ring-fenced per side for sniping.
                            # Reduced from 25 → 15: sniping opportunities
                            # are rare; don't starve passive quoting.

    VOL_WINDOW = 20         # How many mid-price observations to keep
                            # for rolling realized-vol estimate.

    LIMIT = 80              # Position limit per product.

    # ──────────────────────────────────────────────────────────────────

    def run(self, state: TradingState):
        result = {}

        # ── State deserialization ─────────────────────────────────────
        # We persist a dict per product:
        #   { "ema": float, "mid_history": [float, ...] }
        # Wrapped in an outer dict keyed by product name.
        persist: Dict[str, Dict[str, Any]] = {}
        if state.traderData:
            try:
                persist = json.loads(state.traderData)
            except Exception:
                pass

        for product in state.order_depths:
            depth = state.order_depths[product]
            if not depth.buy_orders and not depth.sell_orders:
                continue

            orders: List[Order] = []
            pos = state.position.get(product, 0)
            buy_budget  = max(0, self.LIMIT - pos)
            sell_budget = max(0, self.LIMIT + pos)

            # ══════════════════════════════════════════════════════════
            # 🟢  EMERALDS  — Fixed fair = 10,000
            # ══════════════════════════════════════════════════════════
            if product == "EMERALDS":
                FAIR = 10000

                # --- Snipe mispricings ---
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

                # --- Flatten inventory at fair ---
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

                # --- Passive maker quotes ---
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

                # ── 1. Wall Mid ───────────────────────────────────────
                wall_bid_px = max(bids.keys(), key=lambda p: bids[p])
                wall_ask_px = min(asks.keys(), key=lambda p: -asks[p])
                wall_mid = (wall_bid_px + wall_ask_px) / 2.0

                # ── 2. EMA of wall mid ────────────────────────────────
                prod_state = persist.get(product, {})
                prev_ema = prod_state.get("ema")
                t_ema = (
                    wall_mid if prev_ema is None
                    else wall_mid * self.ALPHA + prev_ema * (1.0 - self.ALPHA)
                )

                # ── 3. Rolling realized volatility (across ticks) ─────
                # v2 computed vol from intra-tick trades — almost always
                # returned the fallback. Now we store a rolling window of
                # wall_mid values across ticks and derive vol from the
                # tick-to-tick changes. Much more meaningful.
                mid_history: List[float] = prod_state.get("mid_history", [])
                mid_history.append(wall_mid)
                if len(mid_history) > self.VOL_WINDOW:
                    mid_history = mid_history[-self.VOL_WINDOW:]

                realized_vol = 1.5  # fallback
                if len(mid_history) >= 3:
                    diffs = [
                        mid_history[i] - mid_history[i - 1]
                        for i in range(1, len(mid_history))
                    ]
                    mean_d = sum(diffs) / len(diffs)
                    var = sum((d - mean_d) ** 2 for d in diffs) / len(diffs)
                    realized_vol = max(0.5, var ** 0.5)

                # Persist updated state
                persist[product] = {
                    "ema": t_ema,
                    "mid_history": mid_history,
                }

                # ── 4. Book imbalance signal ──────────────────────────
                bid_vol   = sum(bids.values())               # positive
                ask_vol   = sum(-v for v in asks.values())    # positive
                total_vol = bid_vol + ask_vol
                imbalance = (
                    (bid_vol - ask_vol) / total_vol
                    if total_vol > 0
                    else 0.0
                )

                # ── 5. Trade-flow signal (aggressor inference) ────────
                # In Prosperity, Trade.quantity is always positive.
                # We infer the aggressor side by comparing the trade
                # price to the current mid: trades at/above mid are
                # buyer-initiated (lifting the ask); below mid are
                # seller-initiated (hitting the bid).
                recent_trades = state.market_trades.get(product, [])
                flow_signal = 0.0
                mid_ref = (best_bid + best_ask) / 2.0

                if recent_trades:
                    buy_flow  = 0.0
                    sell_flow = 0.0
                    for t in recent_trades:
                        if t.price >= mid_ref:
                            buy_flow += abs(t.quantity)
                        else:
                            sell_flow += abs(t.quantity)
                    flow_total = buy_flow + sell_flow
                    if flow_total > 0:
                        flow_imb = (buy_flow - sell_flow) / flow_total
                        flow_signal = flow_imb * self.FLOW_SCALE

                # ── 6. Combined fair value ────────────────────────────
                fair_raw = (
                    t_ema
                    + imbalance * self.IMBALANCE_SCALE
                    + flow_signal
                )

                # ── 7. Inventory skew (linear + cubic) ────────────────
                norm = pos / self.LIMIT
                skew = norm * 2.0 + (norm ** 3) * 3.0
                fair = fair_raw - skew

                # ── 8. Adaptive spread (Avellaneda-Stoikov) ───────────
                # Now using the cross-tick vol, which is actually useful.
                base_spread = max(
                    self.MIN_SPREAD,
                    min(self.MAX_SPREAD, round(realized_vol))
                )

                # ── 9. Position-dependent spread widening ─────────────
                # As inventory grows, widen the quote on the risky side
                # so we're less likely to accumulate even more.
                # The safe side stays at base_spread to attract fills
                # that would reduce inventory.
                abs_norm = abs(norm)
                extra_spread = 0
                if abs_norm > 0.5:
                    # Widen by 1 tick at 50% capacity, 2 at 75%+
                    extra_spread = 1 + int(abs_norm > 0.75)

                if pos > 0:
                    # Long → widen ask less (want to sell), widen bid more
                    spread_buy  = base_spread + extra_spread
                    spread_sell = base_spread
                elif pos < 0:
                    # Short → widen bid less (want to buy), widen ask more
                    spread_buy  = base_spread
                    spread_sell = base_spread + extra_spread
                else:
                    spread_buy  = base_spread
                    spread_sell = base_spread

                # ── 10. Split budget: snipe vs. passive ───────────────
                snipe_buy    = min(buy_budget,  self.SNIPE_RESERVE)
                snipe_sell   = min(sell_budget, self.SNIPE_RESERVE)
                passive_buy  = buy_budget  - snipe_buy
                passive_sell = sell_budget - snipe_sell

                # ── 11. Sniping (ring-fenced budget) ──────────────────
                for ask, vol in sorted(asks.items()):
                    if ask <= fair and snipe_buy > 0:
                        qty = min(snipe_buy, -vol)
                        orders.append(Order(product, ask, qty))
                        snipe_buy  -= qty
                        buy_budget -= qty

                for bid, vol in sorted(bids.items(), reverse=True):
                    if bid >= fair and snipe_sell > 0:
                        qty = min(snipe_sell, vol)
                        orders.append(Order(product, bid, -qty))
                        snipe_sell  -= qty
                        sell_budget -= qty

                # ── 12. Flatten at fair (zero-edge inventory reset) ───
                fair_int = round(fair)
                if pos > 0 and sell_budget > 0 and fair_int in bids:
                    qty = min(sell_budget, bids[fair_int], pos)
                    if qty > 0:
                        orders.append(Order(product, fair_int, -qty))
                        sell_budget  -= qty
                        passive_sell  = max(0, passive_sell - qty)
                elif pos < 0 and buy_budget > 0 and fair_int in asks:
                    qty = min(buy_budget, -asks[fair_int], -pos)
                    if qty > 0:
                        orders.append(Order(product, fair_int, qty))
                        buy_budget  -= qty
                        passive_buy  = max(0, passive_buy - qty)

                # ── 13. Multi-level passive quoting ───────────────────
                # Instead of dumping everything at one price, split
                # across 2 levels: 60% at the tight price, 40% one
                # tick further out. This smooths fill distribution
                # and reduces damage from a single adverse move.
                ideal_buy_1  = math.floor(fair - spread_buy)
                ideal_sell_1 = math.ceil(fair + spread_sell)
                ideal_buy_2  = ideal_buy_1 - 1
                ideal_sell_2 = ideal_sell_1 + 1

                my_bid_1 = min(best_bid + 1, ideal_buy_1)
                my_ask_1 = max(best_ask - 1, ideal_sell_1)
                my_bid_2 = min(best_bid, ideal_buy_2)
                my_ask_2 = max(best_ask, ideal_sell_2)

                # Guard against crossed quotes
                if my_bid_1 >= my_ask_1:
                    my_bid_1 = my_ask_1 - 1
                if my_bid_2 >= my_ask_2:
                    my_bid_2 = my_ask_2 - 1

                # Split: 60% tight, 40% wide
                tight_buy  = int(passive_buy * 0.6)
                wide_buy   = passive_buy - tight_buy
                tight_sell = int(passive_sell * 0.6)
                wide_sell  = passive_sell - tight_sell

                if tight_buy > 0:
                    orders.append(Order(product, my_bid_1, tight_buy))
                if wide_buy > 0 and my_bid_2 < my_bid_1:
                    orders.append(Order(product, my_bid_2, wide_buy))
                elif wide_buy > 0:
                    # Fallback: merge into tight level
                    orders.append(Order(product, my_bid_1, wide_buy))

                if tight_sell > 0:
                    orders.append(Order(product, my_ask_1, -tight_sell))
                if wide_sell > 0 and my_ask_2 > my_ask_1:
                    orders.append(Order(product, my_ask_2, -wide_sell))
                elif wide_sell > 0:
                    orders.append(Order(product, my_ask_1, -wide_sell))

            result[product] = orders

        # ── State serialization ───────────────────────────────────────
        state_out = json.dumps(persist)
        return result, 0, state_out