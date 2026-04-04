import math
import json
from typing import List, Optional, Dict

try:
    from datamodel import OrderDepth, TradingState, Order  # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    # ── Tunable parameters ────────────────────────────────────────────
    # Tweak these based on backtest results. Do NOT touch the logic.

    ALPHA = 0.30           # EMA smoothing. Higher = faster, noisier.

    IMBALANCE_SCALE = 1.5  # How much book imbalance shifts fair value.
                           # Range [0, 3]. 0 = turn off signal entirely.

    FLOW_SCALE = 1.0       # How much trade-flow imbalance shifts fair value.
                           # Range [0, 2]. 0 = turn off signal entirely.

    MIN_SPREAD = 1         # Tightest we'll ever quote (calm markets).
    MAX_SPREAD = 4         # Widest we'll ever quote (chaotic markets).

    SNIPE_RESERVE = 25     # Units reserved per side exclusively for sniping.
                           # Remaining (up to 80) goes to passive quoting.

    def run(self, state: TradingState):
        result = {}

        # ── State deserialization ─────────────────────────────────────
        # Per-product EMA stored as JSON dict. A single float was v1's
        # bug — it would corrupt when a second product was introduced.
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

                # Snipe mispricings on either side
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
                # Deepest bid/ask levels are the most stable estimate
                # of fair value — resistant to thin-book noise.
                wall_bid_px = max(bids.keys(), key=lambda p: bids[p])
                wall_ask_px = min(asks.keys(), key=lambda p: -asks[p])
                wall_mid = (wall_bid_px + wall_ask_px) / 2.0

                # ── 2. EMA of wall mid ────────────────────────────────
                prev_ema = ema_map.get(product)
                t_ema = (
                    wall_mid if prev_ema is None
                    else wall_mid * self.ALPHA + prev_ema * (1.0 - self.ALPHA)
                )
                ema_map[product] = t_ema

                # ── 3. Book imbalance signal ──────────────────────────
                # For a random walk, this is your strongest short-term
                # predictor. If the bid side is overwhelmingly larger,
                # the next tick is more likely to be up — so shift fair
                # value up to avoid selling cheap and buying expensive.
                #
                # imbalance ∈ [-1.0, +1.0]
                #   +1.0 → all bids, no asks  (strong buy pressure)
                #   -1.0 → all asks, no bids  (strong sell pressure)
                bid_vol   = sum(bids.values())           # positive
                ask_vol   = sum(-v for v in asks.values())  # positive
                total_vol = bid_vol + ask_vol
                imbalance = (bid_vol - ask_vol) / total_vol if total_vol > 0 else 0.0

                # ── 4. Trade flow + realized volatility ───────────────
                # market_trades shows what actually happened last tick.
                # Two things extracted:
                #   a) flow_signal: directional pressure from aggressor
                #   b) realized_vol: σ of recent price moves, used for
                #      Avellaneda-Stoikov adaptive spread sizing
                recent_trades = state.market_trades.get(product, [])
                flow_signal   = 0.0
                realized_vol  = 1.5  # fallback σ if no trade history

                if recent_trades:
                    buy_flow  = sum( t.quantity for t in recent_trades if t.quantity > 0)
                    sell_flow = sum(-t.quantity for t in recent_trades if t.quantity < 0)
                    flow_total = buy_flow + sell_flow
                    if flow_total > 0:
                        flow_imb   = (buy_flow - sell_flow) / flow_total  # ∈ [-1, 1]
                        flow_signal = flow_imb * self.FLOW_SCALE

                    # Realized volatility: std dev of consecutive price diffs
                    if len(recent_trades) >= 2:
                        prices = [t.price for t in recent_trades]
                        diffs  = [prices[i] - prices[i-1] for i in range(1, len(prices))]
                        mean_d = sum(diffs) / len(diffs)
                        var    = sum((d - mean_d) ** 2 for d in diffs) / len(diffs)
                        realized_vol = max(1.0, var ** 0.5)

                # ── 5. Combined fair value ────────────────────────────
                # EMA is the baseline. Imbalance and flow signal nudge it
                # toward where price is *about to go*, which is the key
                # to reducing adverse selection on passive quotes.
                fair_raw = t_ema + imbalance * self.IMBALANCE_SCALE + flow_signal

                # ── 6. Inventory skew ─────────────────────────────────
                # Linear + cubic: starts mild, panics near ±LIMIT.
                # Subtracts from fair on long, adds on short.
                norm = pos / LIMIT
                skew = norm * 2.0 + (norm ** 3) * 3.0
                fair = fair_raw - skew

                # ── 7. Adaptive spread (Avellaneda-Stoikov) ───────────
                # Optimal market-maker spread for a random walk is ∝ σ.
                # When price moves are small → narrow spread, capture
                # more fills. When price is jumping → widen, avoid being
                # run over. Clamped to [MIN_SPREAD, MAX_SPREAD].
                spread = max(self.MIN_SPREAD,
                             min(self.MAX_SPREAD, round(realized_vol)))

                # ── 8. Split budget: snipe vs. passive ────────────────
                # Since passive fills are your main PnL source, don't let
                # a large sniping opportunity drain your passive capacity.
                # SNIPE_RESERVE units are ring-fenced for taking.
                # Everything else goes to passive quoting.
                snipe_buy    = min(buy_budget,  self.SNIPE_RESERVE)
                snipe_sell   = min(sell_budget, self.SNIPE_RESERVE)
                passive_buy  = buy_budget  - snipe_buy
                passive_sell = sell_budget - snipe_sell

                # ── 9. Sniping (ring-fenced budget) ───────────────────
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

                # ── 10. Flatten at fair (zero-edge inventory reset) ───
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

                # ── 11. Passive maker quotes ───────────────────────────
                # Post at fair ± spread, but penny the book if book is
                # already tighter. Never let quotes cross.
                ideal_buy  = math.floor(fair - spread)
                ideal_sell = math.ceil(fair + spread)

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
        state_out = json.dumps(ema_map)
        return result, 0, state_out