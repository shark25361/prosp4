import math
import json
from typing import List, Optional, Dict, Tuple

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    # ══════════════════════════════════════════════════════════════════════
    # TUNABLE PARAMETERS
    # Grouped by product. Do NOT touch logic below without understanding it.
    # ══════════════════════════════════════════════════════════════════════

    # ── EMERALDS ──────────────────────────────────────────────────────────
    EMERALD_FAIR        = 10_000   # True fair. Known, fixed.
    EMERALD_SNIPE_EDGE  = 1        # Snipe only if mispriced by ≥ this many ticks.
                                   # 9999 qualifies (9999 < 10000). 10000 does not.
    EMERALD_QUOTE_SKEW  = True     # Shift passive quotes toward fair when inventory builds.
    EMERALD_ONE_SIDE    = 55       # abs(pos) above this → stop quoting the ADDING side.
                                   # At pos=+60 stop bidding. At pos=-60 stop asking.
                                   # Prevents digging deeper into a bad inventory.

    # ── TOMATOES (and future volatile products) ───────────────────────────
    ALPHA               = 0.18     # EMA smoothing. Half-life ~15 ticks. [0.10 – 0.25]
    VWAP_WEIGHT         = 0.35     # Trade VWAP blend weight. 0 = book only.
    VOL_ALPHA           = 0.25     # EWMA smoothing for realized vol (spread sizing).
    PREV_EMA_WEIGHT     = 0.20     # Blend prev EMA into blended_mid before EMA update.
                                   # Extra anchor against single-tick shocks.

    IMBALANCE_SCALE     = 1.0      # Book-imbalance fair-value nudge. [0 – 2]
    FLOW_SCALE          = 0.6      # Trade-flow nudge. [0 – 1.5]
    TREND_TILT          = 0.35     # EMA slope → passive size tilt. [0 – 0.5]
                                   # Rising EMA → quote more on ask, less on bid.

    MIN_SPREAD          = 1        # Tightest passive spread.
    MAX_SPREAD          = 5        # Widest passive spread.

    SNIPE_EDGE          = 1        # Ticks of edge required before sniping.
    SNIPE_RESERVE       = 12       # Units ring-fenced per side for sniping.
    SNIPE_WITH_TREND    = True     # Only snipe buys when EMA is rising (and vice versa).
                                   # Avoids catching falling knives.

    SKEW_LINEAR         = 1.5      # Inventory skew linear coefficient.
    SKEW_CUBIC          = 1.0      # Inventory skew cubic coefficient.
    MAX_SKEW            = 3.0      # Hard cap on total skew in ticks.

    DUMP_THRESHOLD      = 72       # abs(pos) above this → emergency unwind one level.
                                   # Posts aggressively inside the spread to shed units.
    DUMP_TICKS_INSIDE   = 1        # How many ticks inside best bid/ask to post the dump.


    # ══════════════════════════════════════════════════════════════════════
    def run(self, state: TradingState):
        result = {}

        # ── State deserialization ──────────────────────────────────────────
        # Keys:
        #   "{product}"       → EMA of blended mid
        #   "vol_{product}"   → EWMA realized volatility
        #   "prev_{product}"  → previous tick's EMA (for slope/trend)
        ema_map:  Dict[str, float] = {}
        vol_map:  Dict[str, float] = {}
        prev_map: Dict[str, float] = {}

        if state.traderData:
            try:
                raw = json.loads(state.traderData)
                for k, v in raw.items():
                    if k.startswith("vol_"):
                        vol_map[k[4:]] = v
                    elif k.startswith("prev_"):
                        prev_map[k[5:]] = v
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

            # ════════════════════════════════════════════════════════════
            # 🟢  EMERALDS — Fixed fair = 10 000
            # ════════════════════════════════════════════════════════════
            if product == "EMERALDS":
                FAIR = self.EMERALD_FAIR

                # ── EDGE CASE: crossed book ────────────────────────────
                # If best_bid >= best_ask, there's free money on the table.
                # Take the entire crossed quantity before doing anything else.
                bids_e = depth.buy_orders
                asks_e = depth.sell_orders
                if bids_e and asks_e:
                    top_bid = max(bids_e.keys())
                    top_ask = min(asks_e.keys())
                    if top_bid >= top_ask:
                        # Buy at top_ask, sell at top_bid — instant arb
                        arb_qty = min(
                            buy_budget, sell_budget,
                            abs(asks_e[top_ask]), bids_e[top_bid]
                        )
                        if arb_qty > 0:
                            orders.append(Order(product, top_ask,  arb_qty))
                            orders.append(Order(product, top_bid, -arb_qty))
                            buy_budget  -= arb_qty
                            sell_budget -= arb_qty

                # ── 1. Snipe clear mispricings ─────────────────────────
                # Buy anything at FAIR - SNIPE_EDGE or below (i.e. ≤ 9999).
                # Sell anything at FAIR + SNIPE_EDGE or above (i.e. ≥ 10001).
                for ask, vol in sorted(depth.sell_orders.items()):
                    if ask <= FAIR - self.EMERALD_SNIPE_EDGE and buy_budget > 0:
                        qty = min(buy_budget, -vol)
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty

                for bid, vol in sorted(depth.buy_orders.items(), reverse=True):
                    if bid >= FAIR + self.EMERALD_SNIPE_EDGE and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty

                # ── 2. Flatten inventory at fair ──────────────────────
                # Cross the spread at FAIR to unwind stale inventory.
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

                # ── 3. Passive quoting with inventory management ───────
                best_bid_e = max(depth.buy_orders.keys())  if depth.buy_orders  else FAIR - 2
                best_ask_e = min(depth.sell_orders.keys()) if depth.sell_orders else FAIR + 2

                # Skew: long → push both quotes down 1 tick, short → up.
                norm_e = pos / LIMIT
                skew_e = round(norm_e * 1.0)   # ±1 tick max

                my_bid = min(best_bid_e + 1, FAIR - 1) - skew_e
                my_ask = max(best_ask_e - 1, FAIR + 1) - skew_e

                # Clamp: never bid above FAIR-1 or ask below FAIR+1
                my_bid = min(my_bid, FAIR - 1)
                my_ask = max(my_ask, FAIR + 1)
                if my_bid >= my_ask:
                    my_bid = my_ask - 1

                # One-sided quoting: stop adding to the problem side
                # If pos > +EMERALD_ONE_SIDE, don't add more longs.
                # If pos < -EMERALD_ONE_SIDE, don't add more shorts.
                if pos >= self.EMERALD_ONE_SIDE:
                    buy_budget = 0    # no more bids
                elif pos <= -self.EMERALD_ONE_SIDE:
                    sell_budget = 0   # no more asks

                # Size decay: reduce quote size linearly with abs(pos).
                # At pos=0 → 100% of budget. At pos=±LIMIT → 25%.
                decay = max(0.25, 1.0 - abs(norm_e) * 0.75)
                eff_buy  = math.floor(buy_budget  * decay)
                eff_sell = math.floor(sell_budget * decay)

                if eff_buy > 0:
                    orders.append(Order(product, my_bid,  eff_buy))
                if eff_sell > 0:
                    orders.append(Order(product, my_ask, -eff_sell))

            # ════════════════════════════════════════════════════════════
            # 🔴  TOMATOES + future volatile products
            # ════════════════════════════════════════════════════════════
            else:
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks:
                    continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())

                # ── EDGE CASE: crossed book arb ───────────────────────
                if best_bid >= best_ask:
                    arb_qty = min(
                        buy_budget, sell_budget,
                        abs(asks[best_ask]), bids[best_bid]
                    )
                    if arb_qty > 0:
                        orders.append(Order(product, best_ask,  arb_qty))
                        orders.append(Order(product, best_bid, -arb_qty))
                        buy_budget  -= arb_qty
                        sell_budget -= arb_qty

                # ── 1. Book VWAP mid (top-3 levels each side) ─────────
                # Safer than best-mid (noise) or wall-mid (stale).
                def level_vwap(levels: dict, n: int, buy: bool) -> float:
                    items = sorted(levels.items(), reverse=buy)[:n]
                    total_v = sum(abs(v) for _, v in items)
                    if total_v == 0:
                        return items[0][0]
                    return sum(p * abs(v) for p, v in items) / total_v

                book_mid = (
                    level_vwap(bids, 3, True) + level_vwap(asks, 3, False)
                ) / 2.0

                # ── 2. Trade VWAP blend ───────────────────────────────
                recent_trades = state.market_trades.get(product, [])
                trade_vwap: Optional[float] = None
                if recent_trades:
                    tv = sum(abs(t.quantity) for t in recent_trades)
                    if tv > 0:
                        trade_vwap = sum(
                            t.price * abs(t.quantity) for t in recent_trades
                        ) / tv

                blended_mid = (
                    book_mid * (1 - self.VWAP_WEIGHT) + trade_vwap * self.VWAP_WEIGHT
                    if trade_vwap is not None
                    else book_mid
                )

                # Extra anchor: blend in previous EMA to dampen shock jumps.
                prev_ema = ema_map.get(product)
                if prev_ema is not None:
                    blended_mid = (
                        blended_mid * (1 - self.PREV_EMA_WEIGHT)
                        + prev_ema   * self.PREV_EMA_WEIGHT
                    )

                # ── 3. EMA of blended mid ─────────────────────────────
                t_ema = (
                    blended_mid if prev_ema is None
                    else blended_mid * self.ALPHA + prev_ema * (1.0 - self.ALPHA)
                )

                # EMA slope (trend direction) for tilt and snipe filter.
                # Positive = EMA rising = upward trend.
                prev_prev_ema = prev_map.get(product)
                ema_slope = (
                    t_ema - prev_prev_ema
                    if prev_prev_ema is not None
                    else 0.0
                )
                prev_map[product] = t_ema   # store for next tick
                ema_map[product]  = t_ema

                # ── 4. Book imbalance signal ──────────────────────────
                bid_vol   = sum(bids.values())
                ask_vol   = sum(-v for v in asks.values())
                total_vol_b = bid_vol + ask_vol
                imbalance = (
                    (bid_vol - ask_vol) / total_vol_b
                    if total_vol_b > 0 else 0.0
                )

                # ── 5. Trade flow signal ──────────────────────────────
                flow_signal = 0.0
                if recent_trades:
                    buy_flow  = sum( t.quantity for t in recent_trades if t.quantity > 0)
                    sell_flow = sum(-t.quantity for t in recent_trades if t.quantity < 0)
                    flow_total = buy_flow + sell_flow
                    if flow_total > 0:
                        flow_signal = (
                            (buy_flow - sell_flow) / flow_total * self.FLOW_SCALE
                        )

                # ── 6. Combined fair value ────────────────────────────
                fair_raw = t_ema + imbalance * self.IMBALANCE_SCALE + flow_signal

                # ── 7. EWMA realized volatility ───────────────────────
                prev_vol = vol_map.get(product, 1.5)
                if recent_trades and len(recent_trades) >= 2:
                    prices     = [t.price for t in recent_trades]
                    diffs      = [abs(prices[i] - prices[i-1]) for i in range(1, len(prices))]
                    sample_vol = sum(diffs) / len(diffs)
                    ewma_vol   = sample_vol * self.VOL_ALPHA + prev_vol * (1.0 - self.VOL_ALPHA)
                else:
                    ewma_vol = prev_vol
                vol_map[product] = ewma_vol

                # ── 8. Inventory skew ─────────────────────────────────
                norm     = pos / LIMIT
                raw_skew = norm * self.SKEW_LINEAR + (norm ** 3) * self.SKEW_CUBIC
                skew     = max(-self.MAX_SKEW, min(self.MAX_SKEW, raw_skew))
                fair     = fair_raw - skew

                # ── 9. Adaptive spread ────────────────────────────────
                spread = max(self.MIN_SPREAD,
                             min(self.MAX_SPREAD, round(ewma_vol)))

                # ── 10. Momentum-tilted passive size split ─────────────
                # When EMA is rising, bias more capacity toward the ask
                # (we'll fill more buys from eager buyers, less selling).
                # When EMA is falling, bias toward bid.
                # TREND_TILT=0.35 means up to 35% rebalance.
                snipe_buy    = min(buy_budget,  self.SNIPE_RESERVE)
                snipe_sell   = min(sell_budget, self.SNIPE_RESERVE)
                passive_buy  = buy_budget  - snipe_buy
                passive_sell = sell_budget - snipe_sell

                if ema_slope > 0:
                    # EMA rising → tilt: more passive ask capacity, less bid
                    tilt = min(self.TREND_TILT, 1.0)
                    shift = math.floor(min(passive_buy, passive_sell) * tilt)
                    passive_buy  = max(0, passive_buy  - shift)
                    passive_sell = min(sell_budget - snipe_sell, passive_sell + shift)
                elif ema_slope < 0:
                    # EMA falling → tilt: more passive bid capacity, less ask
                    tilt = min(self.TREND_TILT, 1.0)
                    shift = math.floor(min(passive_buy, passive_sell) * tilt)
                    passive_sell = max(0, passive_sell - shift)
                    passive_buy  = min(buy_budget - snipe_buy, passive_buy + shift)

                # ── 11. Emergency inventory dump ──────────────────────
                # When abs(pos) > DUMP_THRESHOLD, post an aggressive order
                # DUMP_TICKS_INSIDE the best quote to shed inventory fast.
                # This takes priority over normal passive quoting.
                dumped_buy = dumped_sell = 0
                if pos > self.DUMP_THRESHOLD and sell_budget > 0:
                    dump_px  = best_bid - self.DUMP_TICKS_INSIDE
                    dump_qty = min(sell_budget, pos - self.DUMP_THRESHOLD)
                    if dump_qty > 0 and dump_px > 0:
                        orders.append(Order(product, dump_px, -dump_qty))
                        sell_budget  -= dump_qty
                        passive_sell -= min(passive_sell, dump_qty)
                        dumped_sell   = dump_qty
                elif pos < -self.DUMP_THRESHOLD and buy_budget > 0:
                    dump_px  = best_ask + self.DUMP_TICKS_INSIDE
                    dump_qty = min(buy_budget, -pos - self.DUMP_THRESHOLD)
                    if dump_qty > 0:
                        orders.append(Order(product, dump_px, dump_qty))
                        buy_budget  -= dump_qty
                        passive_buy -= min(passive_buy, dump_qty)
                        dumped_buy   = dump_qty

                # ── 12. Sniping (with optional trend filter) ──────────
                # SNIPE_WITH_TREND: only snipe buys when EMA is rising
                # (buying into upward momentum) and snipe sells when falling.
                # Prevents taking positions against the trend direction.
                can_snipe_buy  = (not self.SNIPE_WITH_TREND) or (ema_slope >= 0)
                can_snipe_sell = (not self.SNIPE_WITH_TREND) or (ema_slope <= 0)

                for ask, vol in sorted(asks.items()):
                    if ask <= fair - self.SNIPE_EDGE and snipe_buy > 0 and can_snipe_buy:
                        qty = min(snipe_buy, -vol)
                        orders.append(Order(product, ask, qty))
                        snipe_buy  -= qty
                        buy_budget -= qty

                for bid, vol in sorted(bids.items(), reverse=True):
                    if bid >= fair + self.SNIPE_EDGE and snipe_sell > 0 and can_snipe_sell:
                        qty = min(snipe_sell, vol)
                        orders.append(Order(product, bid, -qty))
                        snipe_sell  -= qty
                        sell_budget -= qty

                # ── 13. Flatten at fair ───────────────────────────────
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

                # ── 14. Passive maker quotes ──────────────────────────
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

        # ── State serialization ────────────────────────────────────────────
        state_dict: Dict[str, float] = {}
        state_dict.update(ema_map)
        for p, v in vol_map.items():
            state_dict[f"vol_{p}"] = v
        for p, v in prev_map.items():
            state_dict[f"prev_{p}"] = v

        return result, 0, json.dumps(state_dict)