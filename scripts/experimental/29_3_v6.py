import math
import json
from typing import List, Optional, Dict

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


# ══════════════════════════════════════════════════════════════════════════════
#  DESIGN PHILOSOPHY — derived from backtesting charts
#
#  v1 chart: smooth linear climb, ~15 PnL/1000 ticks, never drops. That slope
#  comes from passive spread-capture on EMERALDS. It works. Don't touch it.
#
#  v5 chart: faster early, then oscillates and flatlines after tick 145K.
#  Cause: aggressive sniping builds large positions that passive quoting can't
#  unwind. The strategy fights itself in the late game.
#
#  LESSON: the biggest lever is not adding new signals. It is:
#    1. Fixing the passive quoting size bug in EMERALDS (quotes full budget
#       even when already long 70 — so fills the wrong direction).
#    2. Fixing the fair value anchor for TOMATOES (wall_mid is wrong).
#    3. Fixing the sniping edge threshold (zero-edge snipe = paying spread).
#    4. Adding quote skew for inventory management (smooth, not aggressive).
#
#  Everything else — trend filters, dump thresholds, flow signals — adds
#  complexity that the chart evidence shows is NET NEGATIVE for this dataset.
#
#  TARGET: a straight, steep slope all the way to tick 200K.
# ══════════════════════════════════════════════════════════════════════════════


class Trader:

    # ── EMERALDS ──────────────────────────────────────────────────────────────
    E_FAIR       = 10_000

    # Position thresholds for passive quoting:
    # Below SOFT: quote full budget both sides.
    # SOFT to HARD: linearly reduce the "adding" side (side that grows |pos|).
    # Above HARD: quote the reducing side only (one-sided quoting).
    E_SOFT       = 40    # start reducing adding-side size here
    E_HARD       = 65    # stop adding-side quoting entirely here

    # ── TOMATOES ─────────────────────────────────────────────────────────────
    # Fair value: VWAP of top-3 book levels blended with trade VWAP.
    # EMA smoothed with ALPHA. Lower ALPHA = more smoothing.
    ALPHA        = 0.15   # ~4-tick half-life. Faster than v3's 0.18 but much
                          # slower than v1's 0.35 which gave almost no smoothing.
    VWAP_W       = 0.25   # trade VWAP blend weight [0–0.40]

    # Spread: set to EWMA of realized tick-to-tick vol, clamped to [MIN, MAX].
    MIN_SPREAD   = 1
    MAX_SPREAD   = 4
    VOL_ALPHA    = 0.15   # EWMA smoothing for vol estimate

    # Sniping: require at least SNIPE_EDGE ticks of edge before taking.
    # 0 = zero-edge (v1's mistake: pays spread for zero expected return).
    # 1 = 1 tick edge (conservative, only clear mispricings).
    SNIPE_EDGE   = 1
    SNIPE_MAX    = 15     # max units to snipe per side per tick
                          # keeps passive quoting as PRIMARY PnL source

    # Inventory skew: shift both quotes toward reducing |pos|.
    # Linear only — no cubic. Cubic explodes at pos=±78.
    # Capped at SKEW_CAP ticks so quotes never go wild.
    SKEW_COEF    = 1.2    # ticks of fair-value shift per unit of norm=pos/LIMIT
    SKEW_CAP     = 2.0    # hard cap


    def run(self, state: TradingState):
        result = {}

        # ── State: ema_map + vol_map ──────────────────────────────────────────
        ema_map: Dict[str, float] = {}
        vol_map: Dict[str, float] = {}

        if state.traderData:
            try:
                raw = json.loads(state.traderData)
                for k, v in raw.items():
                    if k.startswith("v_"):
                        vol_map[k[2:]] = v
                    else:
                        ema_map[k] = v
            except Exception:
                pass

        for product in state.order_depths:
            depth = state.order_depths[product]
            bids  = depth.buy_orders    # { price: +vol }
            asks  = depth.sell_orders   # { price: -vol }

            if not bids or not asks:
                continue

            orders:     List[Order] = []
            pos         = state.position.get(product, 0)
            LIMIT       = 80
            buy_cap     = max(0, LIMIT - pos)
            sell_cap    = max(0, LIMIT + pos)
            best_bid    = max(bids.keys())
            best_ask    = min(asks.keys())

            # ════════════════════════════════════════════════════════════════
            # 🟢  EMERALDS — fair = 10 000, fixed, known
            # ════════════════════════════════════════════════════════════════
            if product == "EMERALDS":
                F = self.E_FAIR

                # ── 1. Snipe mispricings (risk-free, we know exact fair) ───
                # Buy every ask below 10000. Sell every bid above 10000.
                # No edge threshold needed here — fair is known with certainty.
                for px, vol in sorted(asks.items()):
                    if px < F and buy_cap > 0:
                        qty = min(buy_cap, -vol)
                        orders.append(Order(product, px, qty))
                        buy_cap -= qty

                for px, vol in sorted(bids.items(), reverse=True):
                    if px > F and sell_cap > 0:
                        qty = min(sell_cap, vol)
                        orders.append(Order(product, px, -qty))
                        sell_cap -= qty

                # ── 2. Zero-edge flatten at exactly fair ──────────────────
                # If someone posts AT 10000, use them to revert inventory.
                if pos > 0 and sell_cap > 0 and F in bids:
                    qty = min(sell_cap, bids[F], pos)
                    if qty > 0:
                        orders.append(Order(product, F, -qty))
                        sell_cap -= qty
                elif pos < 0 and buy_cap > 0 and F in asks:
                    qty = min(buy_cap, -asks[F], -pos)
                    if qty > 0:
                        orders.append(Order(product, F, qty))
                        buy_cap -= qty

                # ── 3. Passive quotes with position-aware sizing ──────────
                #
                # THE KEY FIX vs v1:
                # v1 posted full buy_cap as bid every tick regardless of pos.
                # At pos=+60 that means 20 more units of long — wrong direction.
                # We now scale down the "adding" side as pos grows.
                #
                # "Adding side":
                #   pos > 0 → bids are the adding side (would make us longer)
                #   pos < 0 → asks are the adding side (would make us shorter)
                #
                # Sizing rule (linear):
                #   |pos| ≤ E_SOFT  → full budget
                #   |pos| ∈ [E_SOFT, E_HARD] → linearly decay to 0
                #   |pos| > E_HARD  → 0 (stop quoting that side)

                abs_pos  = abs(pos)
                soft, hard = self.E_SOFT, self.E_HARD

                if abs_pos <= soft:
                    adding_frac = 1.0
                elif abs_pos >= hard:
                    adding_frac = 0.0
                else:
                    adding_frac = 1.0 - (abs_pos - soft) / (hard - soft)

                # Quote prices: penny the book, stay inside fair
                my_bid = min(best_bid + 1, F - 1)
                my_ask = max(best_ask - 1, F + 1)
                if my_bid >= my_ask:
                    my_bid = my_ask - 1

                if pos >= 0:
                    # Long/flat: adding=bids → shrink bid size
                    bid_sz  = math.floor(buy_cap  * adding_frac)
                    ask_sz  = sell_cap
                else:
                    # Short: adding=asks → shrink ask size
                    bid_sz  = buy_cap
                    ask_sz  = math.floor(sell_cap * adding_frac)

                if bid_sz > 0:
                    orders.append(Order(product, my_bid,  bid_sz))
                if ask_sz > 0:
                    orders.append(Order(product, my_ask, -ask_sz))

            # ════════════════════════════════════════════════════════════════
            # 🔴  TOMATOES — fair estimated from book + trade history
            # ════════════════════════════════════════════════════════════════
            else:
                # ── 1. Book fair value: VWAP of top-3 levels ─────────────
                # WHY NOT wall_mid: deepest level = most stale. Moves last.
                # WHY NOT best_mid: single-price mid is noisy.
                # Top-3 VWAP: responsive, stable, uses real volume weights.
                def vwap3(levels: dict, buy_side: bool) -> float:
                    items = sorted(levels.items(), reverse=buy_side)[:3]
                    tv    = sum(abs(v) for _, v in items)
                    if tv == 0:
                        return items[0][0]
                    return sum(p * abs(v) for p, v in items) / tv

                book_mid = (vwap3(bids, True) + vwap3(asks, False)) / 2.0

                # ── 2. Blend with trade VWAP ──────────────────────────────
                recent  = state.market_trades.get(product, [])
                t_vwap: Optional[float] = None
                if recent:
                    tv = sum(abs(t.quantity) for t in recent)
                    if tv > 0:
                        t_vwap = sum(t.price * abs(t.quantity) for t in recent) / tv

                mid = (
                    book_mid * (1.0 - self.VWAP_W) + t_vwap * self.VWAP_W
                    if t_vwap is not None else book_mid
                )

                # ── 3. EMA smoothing ──────────────────────────────────────
                prev_ema = ema_map.get(product)
                ema = (mid if prev_ema is None
                       else mid * self.ALPHA + prev_ema * (1.0 - self.ALPHA))
                ema_map[product] = ema

                # ── 4. Book imbalance: tiny nudge toward pressure side ────
                # If bids >> asks in volume, next tick probably up.
                # Nudge fair up slightly so we don't sell cheap.
                bvol = sum(bids.values())
                avol = sum(-v for v in asks.values())
                tv2  = bvol + avol
                imb  = (bvol - avol) / tv2 if tv2 > 0 else 0.0
                fair_raw = ema + imb * 0.6   # max ±0.6 tick nudge

                # ── 5. Inventory skew (linear, capped) ───────────────────
                # Shift fair down when long (so we quote lower → faster sell)
                # Shift fair up when short (quote higher → faster buy).
                # This is the clean way to unwind — not aggressive dumping.
                norm     = pos / LIMIT
                skew     = max(-self.SKEW_CAP,
                               min(self.SKEW_CAP, norm * self.SKEW_COEF))
                fair     = fair_raw - skew

                # ── 6. EWMA realized vol → spread ────────────────────────
                prev_vol = vol_map.get(product, 1.5)
                if recent and len(recent) >= 2:
                    prices  = [t.price for t in recent]
                    diffs   = [abs(prices[i] - prices[i-1])
                               for i in range(1, len(prices))]
                    s_vol   = sum(diffs) / len(diffs)
                    ewvol   = s_vol * self.VOL_ALPHA + prev_vol * (1.0 - self.VOL_ALPHA)
                else:
                    ewvol   = prev_vol
                vol_map[product] = ewvol

                spread = max(self.MIN_SPREAD, min(self.MAX_SPREAD, round(ewvol)))

                # ── 7. Sniping — edge-gated, capped ──────────────────────
                # Only take when there is genuine edge (≥ SNIPE_EDGE tick).
                # Cap at SNIPE_MAX to preserve budget for passive quoting.
                # v1's mistake: ask <= fair (zero edge) → pays spread for nothing.
                sn_buy = sn_sell = 0

                for px, vol in sorted(asks.items()):
                    if (px <= fair - self.SNIPE_EDGE
                            and sn_buy < self.SNIPE_MAX
                            and buy_cap > 0):
                        qty = min(buy_cap, self.SNIPE_MAX - sn_buy, -vol)
                        orders.append(Order(product, px, qty))
                        buy_cap -= qty
                        sn_buy  += qty

                for px, vol in sorted(bids.items(), reverse=True):
                    if (px >= fair + self.SNIPE_EDGE
                            and sn_sell < self.SNIPE_MAX
                            and sell_cap > 0):
                        qty = min(sell_cap, self.SNIPE_MAX - sn_sell, vol)
                        orders.append(Order(product, px, -qty))
                        sell_cap -= qty
                        sn_sell  += qty

                # ── 8. Soft flatten at fair (zero-edge, inventory reset) ──
                fair_int = round(fair)
                if pos > 0 and sell_cap > 0 and fair_int in bids:
                    qty = min(sell_cap, bids[fair_int], pos)
                    if qty > 0:
                        orders.append(Order(product, fair_int, -qty))
                        sell_cap -= qty
                elif pos < 0 and buy_cap > 0 and fair_int in asks:
                    qty = min(buy_cap, -asks[fair_int], -pos)
                    if qty > 0:
                        orders.append(Order(product, fair_int, qty))
                        buy_cap -= qty

                # ── 9. Passive maker quotes ───────────────────────────────
                # Post at fair ± spread, but join the book if it's tighter.
                # "Join the book" = penny best_bid / best_ask to get queue
                # priority while still maintaining minimum edge (spread).
                ideal_bid = math.floor(fair - spread)
                ideal_ask = math.ceil(fair  + spread)

                my_bid = min(best_bid + 1, ideal_bid)
                my_ask = max(best_ask - 1, ideal_ask)

                if my_bid >= my_ask:
                    my_bid = my_ask - 1

                if buy_cap > 0:
                    orders.append(Order(product, my_bid,  buy_cap))
                if sell_cap > 0:
                    orders.append(Order(product, my_ask, -sell_cap))

            result[product] = orders

        # ── Serialize ─────────────────────────────────────────────────────────
        out: Dict[str, float] = dict(ema_map)
        for p, v in vol_map.items():
            out[f"v_{p}"] = v
        return result, 0, json.dumps(out)