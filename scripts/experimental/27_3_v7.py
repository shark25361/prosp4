import math
from typing import List, Optional

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    def run(self, state: TradingState):
        result = {}

        # ============================================================
        # STATE RECOVERY: "fast_ema;slow_ema"
        # Zero-dependency string split — minimal latency overhead.
        # Only TOMATOES uses this; EMERALDS has a fixed fair value.
        # ============================================================
        t_fast: Optional[float] = None
        t_slow: Optional[float] = None
        if state.traderData:
            try:
                raw_f, raw_s = state.traderData.split(";")
                t_fast = float(raw_f)
                t_slow = float(raw_s)
            except Exception:
                pass  # First tick or corrupted state — reinitialise below

        for product in ["EMERALDS", "TOMATOES"]:
            if product not in state.order_depths:
                continue

            depth = state.order_depths[product]
            orders: List[Order] = []
            pos = state.position.get(product, 0)
            LIMIT = 80

            # ──────────────────────────────────────────────────────
            # 🛡️ BUDGET LOCK  (position-aware hard caps)
            # buy_budget  = how many more units we can BUY  before hitting +LIMIT
            # sell_budget = how many more units we can SELL before hitting -LIMIT
            # ──────────────────────────────────────────────────────
            buy_budget  = max(0, LIMIT - pos)
            sell_budget = max(0, LIMIT + pos)

            # ══════════════════════════════════════════════════════
            # 🟢  EMERALDS  –  Fixed-fair tight market-making
            # Fair value = 10 000 (hard-coded, highly stable product)
            # ══════════════════════════════════════════════════════
            if product == "EMERALDS":
                FAIR = 10000

                # 1. AGGRESSIVE SNIPING — take any order strictly inside fair
                for ask, vol in sorted(depth.sell_orders.items()):
                    if ask < FAIR and buy_budget > 0:
                        qty = min(buy_budget, -vol)   # sell_orders have negative volume
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty

                for bid, vol in sorted(depth.buy_orders.items(), reverse=True):
                    if bid > FAIR and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty

                # 2. CLOSE-AT-FAIR (earns ±0 but frees capacity for profitable passive quotes)
                # ► v6 BUG FIX: old code posted unconditionally at 10000, burning sell_budget on
                #   orders that might never fill.  We now gate on actual book volume at FAIR so
                #   this only fires (and only uses budget) when an honest counterparty is there.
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

                # 3. PASSIVE QUEUE-JUMPING (penny the market, profit-floor enforced)
                # Posts just inside the market-maker quotes so we're filled before them,
                # but never at or past fair (would earn zero or lose money).
                best_bid = max(depth.buy_orders.keys()) if depth.buy_orders else FAIR - 2
                best_ask = min(depth.sell_orders.keys()) if depth.sell_orders else FAIR + 2

                my_bid = min(best_bid + 1, FAIR - 1)   # ≤ 9 999; always profitable
                my_ask = max(best_ask - 1, FAIR + 1)   # ≥ 10 001; always profitable

                if buy_budget > 0:
                    orders.append(Order(product, my_bid, buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            # ══════════════════════════════════════════════════════
            # 🔴  TOMATOES  –  Dual-EMA MACD + Adaptive Spreads
            # Fair value is dynamic; we track momentum to stay ahead.
            # ══════════════════════════════════════════════════════
            elif product == "TOMATOES":
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks:
                    continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())
                spread = best_ask - best_bid   # current market spread (ticks)

                # ── Step 1: Deep-book VWAP micro-price ──────────────
                # Weighs all visible bid/ask levels by volume — far
                # more accurate than the simple mid-price, especially
                # when the book is asymmetric (a key Tomatoes trait).
                total_bid_vol = sum(bids.values())
                total_ask_vol = sum(-v for v in asks.values())
                bid_vwap = (sum(p * v for p, v in bids.items()) / total_bid_vol
                            if total_bid_vol > 0 else best_bid)
                ask_vwap = (sum(p * -v for p, v in asks.items()) / total_ask_vol
                            if total_ask_vol > 0 else best_ask)
                vwap_micro = (bid_vwap * total_ask_vol + ask_vwap * total_bid_vol) / (
                    total_bid_vol + total_ask_vol)

                # ── Step 2: Dual EMA update ──────────────────────────
                # FAST (α=0.35, ≈5-period): tracks near-term price
                # SLOW (α=0.10, ≈19-period): stable long-term baseline
                # Using vwap_micro as input (better than raw mid-price).
                FAST_A = 0.35
                SLOW_A = 0.10
                if t_fast is None:
                    t_fast = vwap_micro
                    t_slow = vwap_micro
                else:
                    t_fast = vwap_micro * FAST_A + t_fast * (1.0 - FAST_A)
                    t_slow = vwap_micro * SLOW_A + t_slow * (1.0 - SLOW_A)

                # ── Step 3: Robust weighted-blend fair value ─────────
                # 70% fast EMA keeps us responsive to near-term moves;
                # 30% slow EMA adds stability and damps noise spikes.
                # Avoids the directional "MACD projection" which overshoots
                # on mean-reverting days and undershoots on trends —
                # neither is predictable in advance, so we stay neutral.
                fair = 0.70 * t_fast + 0.30 * t_slow

                # ── Step 4: Linear + cubic inventory skew ────────────
                # v6 used a pure cubic skew that was passive below pos=60.
                # Adding a linear term means the bot starts defending its
                # inventory from the very first unit, not just near limits.
                #   norm = ±1 at max inventory, 0 when flat
                #   skew ranges from ≈0 (flat) to ≈5 (at limit)
                norm = pos / LIMIT                            # [-1.0, 1.0]
                skew = norm * 2.0 + (norm ** 3) * 3.0        # up to ±5.0 ticks
                fair -= skew                                  # shifts our fair value

                # ── Step 5: Adaptive taker & maker margins ───────────
                # Fixed margins are a mistake: Tomatoes' spread oscillates
                # between 6 and 18 ticks.  We scale with observed spread
                # so we're not too tight in wide markets (fills garbage
                # flow) nor too wide in narrow markets (misses clean edge).
                taker_margin = max(0.50, spread * 0.25)   # >= 0.5 ticks
                maker_margin = max(1.00, spread * 0.30)   # >= 1.0 ticks

                # ── Step 6: Asymmetric sniping ───────────────────────
                for ask, vol in sorted(asks.items()):
                    if ask <= fair - taker_margin and buy_budget > 0:
                        qty = min(buy_budget, -vol)
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty

                for bid, vol in sorted(bids.items(), reverse=True):
                    if bid >= fair + taker_margin and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty

                # ── Step 7: Passive quoting (maker) ──────────────────
                # math.floor/ceil used explicitly — no +0.99 ceiling hack.
                ideal_buy  = math.floor(fair - maker_margin)
                ideal_sell = math.ceil(fair + maker_margin)

                my_bid = min(best_bid + 1, ideal_buy)    # queue priority, respect margin
                my_ask = max(best_ask - 1, ideal_sell)   # queue priority, respect margin

                # Final safety: prevent spread inversion
                if my_bid >= my_ask:
                    my_bid = my_ask - 1

                if buy_budget > 0:
                    orders.append(Order(product, my_bid, buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            result[product] = orders

        # ── Compact state string: "fast_ema;slow_ema" ────────────────
        state_out = f"{t_fast};{t_slow}" if t_fast is not None else ""
        return result, 0, state_out
