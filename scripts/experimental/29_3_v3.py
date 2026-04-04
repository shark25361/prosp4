import math
import json
from typing import List, Optional, Dict

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    # ══════════════════════════════════════════════════════════════════
    # TUNABLE PARAMETERS  — backtest before touching logic below
    # ══════════════════════════════════════════════════════════════════

    # ── EMA / fair-value ──────────────────────────────────────────────
    ALPHA          = 0.18   # EMA smoothing on VWAP-mid. [0.10 – 0.25]
                            # Lower = smoother, less noise, more lag.
                            # v1 used 0.35 (too fast); 0.18 is ~15-tick half-life.

    VWAP_WEIGHT    = 0.30   # Blend weight for trade VWAP vs book VWAP mid.
                            # 0 = ignore trade history entirely.

    # ── Signal weights ────────────────────────────────────────────────
    IMBALANCE_SCALE = 1.2   # Book-imbalance nudge. [0 – 2].
                            # Positive = shift fair toward pressure side.
    FLOW_SCALE      = 0.8   # Trade-flow nudge. [0 – 1.5].

    # ── Spread control ────────────────────────────────────────────────
    MIN_SPREAD     = 1      # Tightest passive spread (calm book).
    MAX_SPREAD     = 4      # Widest passive spread (jumping vol).
    VOL_ALPHA      = 0.25   # EWMA smoothing for realized volatility.
                            # Persistent across ticks via state.

    # ── Sniping ───────────────────────────────────────────────────────
    SNIPE_EDGE     = 1      # Minimum ticks of edge required to snipe.
                            # ask must be <= fair - SNIPE_EDGE to buy.
                            # v1 used 0 (zero-edge snipe = paying spread for nothing).
    SNIPE_RESERVE  = 15     # Units ring-fenced per side for sniping.
                            # Remainder goes to passive quoting.

    # ── Inventory skew ────────────────────────────────────────────────
    SKEW_LINEAR    = 1.5    # Linear term: mild skew at small positions.
    SKEW_CUBIC     = 1.5    # Cubic term: panic near ±LIMIT.
                            # Combined skew capped at ±MAX_SKEW ticks.
    MAX_SKEW       = 3.0    # Hard cap: never shift fair by more than this.

    # ── Emeralds passive sizing ───────────────────────────────────────
    # Quote size shrinks as abs(pos) grows, to reduce inventory variance.
    # At pos=0 → full budget. At pos=±LIMIT → 0.
    EMERALD_SIZE_DECAY = True


    def run(self, state: TradingState):
        result = {}

        # ── State deserialization ─────────────────────────────────────
        # ema_map  : { product: ema_value }
        # vol_map  : { product: ewma_vol }
        # Both stored together as a single JSON dict with prefixed keys.
        ema_map: Dict[str, float] = {}
        vol_map: Dict[str, float] = {}

        if state.traderData:
            try:
                raw = json.loads(state.traderData)
                for k, v in raw.items():
                    if k.startswith("vol_"):
                        vol_map[k[4:]] = v
                    else:
                        ema_map[k] = v
            except Exception:
                pass

        for product in state.order_depths:
            depth = state.order_depths[product]
            if not depth.buy_orders and not depth.sell_orders:
                continue

            orders: List[Order] = []
            pos         = state.position.get(product, 0)
            LIMIT       = 80
            buy_budget  = max(0, LIMIT - pos)
            sell_budget = max(0, LIMIT + pos)

            # ══════════════════════════════════════════════════════════
            # 🟢  EMERALDS  — Known fair = 10 000, mean-reverting
            # ══════════════════════════════════════════════════════════
            if product == "EMERALDS":
                FAIR = 10000

                # ── 1. Snipe clear mispricings (require 1-tick edge) ──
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

                # ── 2. Flatten inventory at fair (zero-edge reset) ────
                # Crosses the spread at fair to unwind stale inventory.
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

                # ── 3. Inventory skew on passive quotes ───────────────
                # Shift both bid and ask toward fair when long,
                # and away from fair when short. This makes us
                # statistically more likely to revert, not accumulate.
                norm = pos / LIMIT                         # ∈ [-1, 1]
                skew_ticks = norm * 1.0                    # mild: ±1 tick max at limits

                best_bid = max(depth.buy_orders.keys()) if depth.buy_orders else FAIR - 2
                best_ask = min(depth.sell_orders.keys()) if depth.sell_orders else FAIR + 2

                # ideal quotes respect the book but stay inside fair
                my_bid = min(best_bid + 1, FAIR - 1)
                my_ask = max(best_ask - 1, FAIR + 1)

                # apply skew: long → lower both, short → raise both
                my_bid = round(my_bid - skew_ticks)
                my_ask = round(my_ask - skew_ticks)

                # never cross fair
                my_bid = min(my_bid, FAIR - 1)
                my_ask = max(my_ask, FAIR + 1)

                if my_bid >= my_ask:
                    my_bid = my_ask - 1

                # ── 4. Size decay: quote less as position grows ───────
                if self.EMERALD_SIZE_DECAY:
                    decay = max(0.0, 1.0 - abs(norm) * 0.8)
                    buy_budget  = math.floor(buy_budget  * decay) if norm > 0  else buy_budget
                    sell_budget = math.floor(sell_budget * decay) if norm < 0  else sell_budget

                if buy_budget > 0:
                    orders.append(Order(product, my_bid,  buy_budget))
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

                # ── 1. Book VWAP mid (top-3 levels each side) ─────────
                # VWAP of depth is more stable than best-bid/ask mid
                # and more reactive than the "deepest level" (wall) mid.
                # Top-3 levels balances recency vs noise.
                def level_vwap(levels_dict, n=3, buy_side=True):
                    items = sorted(
                        levels_dict.items(),
                        reverse=buy_side
                    )[:n]
                    total_v = sum(abs(v) for _, v in items)
                    if total_v == 0:
                        return items[0][0]
                    return sum(p * abs(v) for p, v in items) / total_v

                book_bid_vwap = level_vwap(bids, n=3, buy_side=True)
                book_ask_vwap = level_vwap(asks, n=3, buy_side=False)
                book_mid      = (book_bid_vwap + book_ask_vwap) / 2.0

                # ── 2. Blend with trade VWAP ──────────────────────────
                # Trade VWAP = what actually printed last tick.
                # Blending damps our fair value against single-tick shocks.
                recent_trades = state.market_trades.get(product, [])
                trade_vwap: Optional[float] = None
                if recent_trades:
                    total_v = sum(abs(t.quantity) for t in recent_trades)
                    if total_v > 0:
                        trade_vwap = sum(
                            t.price * abs(t.quantity) for t in recent_trades
                        ) / total_v

                blended_mid = (
                    book_mid * (1 - self.VWAP_WEIGHT) + trade_vwap * self.VWAP_WEIGHT
                    if trade_vwap is not None
                    else book_mid
                )

                # ── 3. EMA of blended mid ─────────────────────────────
                # Persistent cross-tick smoothing. Removes tick-level noise
                # while staying responsive to genuine price moves.
                prev_ema = ema_map.get(product)
                t_ema = (
                    blended_mid if prev_ema is None
                    else blended_mid * self.ALPHA + prev_ema * (1.0 - self.ALPHA)
                )
                ema_map[product] = t_ema

                # ── 4. Book imbalance signal ──────────────────────────
                # If bid-side volume >> ask-side, next tick likely up.
                # Nudge fair up so we don't sell cheap into buy pressure.
                bid_vol   = sum(bids.values())                  # positive
                ask_vol   = sum(-v for v in asks.values())      # positive
                total_vol = bid_vol + ask_vol
                imbalance = (bid_vol - ask_vol) / total_vol if total_vol > 0 else 0.0
                # imbalance ∈ [-1, +1]

                # ── 5. Trade flow signal ──────────────────────────────
                # Aggressive buys > sells → upward pressure.
                flow_signal = 0.0
                if recent_trades:
                    buy_flow  = sum( t.quantity for t in recent_trades if t.quantity > 0)
                    sell_flow = sum(-t.quantity for t in recent_trades if t.quantity < 0)
                    flow_total = buy_flow + sell_flow
                    if flow_total > 0:
                        flow_signal = (buy_flow - sell_flow) / flow_total * self.FLOW_SCALE

                # ── 6. Combined fair (EMA + signals) ─────────────────
                fair_raw = t_ema + imbalance * self.IMBALANCE_SCALE + flow_signal

                # ── 7. EWMA realized volatility (persistent) ──────────
                # Cross-tick EWMA makes spread sizing stable instead of
                # jumping on every 2-trade sample. Fallback = 1.5 ticks.
                prev_vol = vol_map.get(product, 1.5)
                if recent_trades and len(recent_trades) >= 2:
                    prices  = [t.price for t in recent_trades]
                    diffs   = [abs(prices[i] - prices[i-1]) for i in range(1, len(prices))]
                    sample_vol = sum(diffs) / len(diffs)
                    ewma_vol = sample_vol * self.VOL_ALPHA + prev_vol * (1.0 - self.VOL_ALPHA)
                else:
                    ewma_vol = prev_vol   # carry forward; don't reset on empty ticks
                vol_map[product] = ewma_vol

                # ── 8. Inventory skew ─────────────────────────────────
                # Linear + cubic. Cubic panics near limits.
                # Hard-capped at MAX_SKEW to prevent wild fair-value shifts.
                norm = pos / LIMIT
                raw_skew = norm * self.SKEW_LINEAR + (norm ** 3) * self.SKEW_CUBIC
                skew     = max(-self.MAX_SKEW, min(self.MAX_SKEW, raw_skew))
                fair     = fair_raw - skew

                # ── 9. Adaptive spread (EWMA vol-based) ───────────────
                # Wider when price is jumping, tighter in calm markets.
                spread = max(self.MIN_SPREAD,
                             min(self.MAX_SPREAD, round(ewma_vol)))

                # ── 10. Split budget: snipe vs. passive ───────────────
                snipe_buy    = min(buy_budget,  self.SNIPE_RESERVE)
                snipe_sell   = min(sell_budget, self.SNIPE_RESERVE)
                passive_buy  = buy_budget  - snipe_buy
                passive_sell = sell_budget - snipe_sell

                # ── 11. Sniping (SNIPE_EDGE: require real edge) ───────
                # ask <= fair - SNIPE_EDGE → we have at least SNIPE_EDGE
                # ticks of edge before paying the spread.
                # v1 used ask <= fair (zero-edge) which burned capital.
                for ask, vol in sorted(asks.items()):
                    if ask <= fair - self.SNIPE_EDGE and snipe_buy > 0:
                        qty = min(snipe_buy, -vol)
                        orders.append(Order(product, ask, qty))
                        snipe_buy  -= qty
                        buy_budget -= qty

                for bid, vol in sorted(bids.items(), reverse=True):
                    if bid >= fair + self.SNIPE_EDGE and snipe_sell > 0:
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
                        passive_sell -= min(passive_sell, qty)
                elif pos < 0 and buy_budget > 0 and fair_int in asks:
                    qty = min(buy_budget, -asks[fair_int], -pos)
                    if qty > 0:
                        orders.append(Order(product, fair_int, qty))
                        buy_budget  -= qty
                        passive_buy -= min(passive_buy, qty)

                # ── 13. Passive maker quotes ──────────────────────────
                # Post at fair ± spread. Penny the book if tighter,
                # but never cross. We post at best_bid+1 / best_ask-1
                # when that is inside our ideal spread (book-join logic).
                ideal_buy  = math.floor(fair - spread)
                ideal_sell = math.ceil(fair  + spread)

                my_bid = min(best_bid + 1, ideal_buy)
                my_ask = max(best_ask - 1, ideal_sell)

                if my_bid >= my_ask:
                    my_bid = my_ask - 1

                if passive_buy > 0:
                    orders.append(Order(product, my_bid,  passive_buy))
                if passive_sell > 0:
                    orders.append(Order(product, my_ask, -passive_sell))

            result[product] = orders

        # ── State serialization ───────────────────────────────────────
        # Merge ema_map and vol_map into one dict with "vol_" prefix for vol.
        state_dict = dict(ema_map)
        for prod, v in vol_map.items():
            state_dict[f"vol_{prod}"] = v

        return result, 0, json.dumps(state_dict)