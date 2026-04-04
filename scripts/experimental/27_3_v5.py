from typing import List, Dict, Any

try:
    from datamodel import OrderDepth, TradingState, Order # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order


class Trader:
    def run(self, state):
        result = {}
        # Zero-Lag Memory
        t_ema = float(state.traderData) if state.traderData else None
        
        for product in ["EMERALDS", "TOMATOES"]:
            if product not in state.order_depths: continue
            
            depth = state.order_depths[product]
            orders = []
            pos = state.position.get(product, 0)
            LIMIT = 80
            
            # ==========================================
            # 🛡️ THE BUDGET LOCK (Fixes the Silent Rejection)
            # ==========================================
            # We calculate our absolute max volume for the tick once.
            buy_budget = max(0, LIMIT - pos)
            sell_budget = max(0, LIMIT + pos)

            # =========================
            # 🟢 EMERALDS (Dynamic Pennying)
            # =========================
            if product == "EMERALDS":
                # 1. SNIPE ASKS (Using our Buy Budget)
                for ask, vol in sorted(depth.sell_orders.items()):
                    if ask < 10000 and buy_budget > 0:
                        qty = min(buy_budget, -vol) # vol is negative
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty
                
                # 2. SNIPE BIDS (Using our Sell Budget)
                for bid, vol in sorted(depth.buy_orders.items(), reverse=True):
                    if bid > 10000 and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty
                
                # 3. PASSIVE QUEUE JUMPING
                best_bid = max(depth.buy_orders.keys()) if depth.buy_orders else 9998
                best_ask = min(depth.sell_orders.keys()) if depth.sell_orders else 10002
                
                # We penny the market, but refuse to quote worse than our profitable margins
                my_bid = min(best_bid + 1, 9999)
                my_ask = max(best_ask - 1, 10001)

                # Fill the remaining budget perfectly
                if buy_budget > 0:
                    orders.append(Order(product, my_bid, buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            # =========================
            # 🔴 TOMATOES (Zero-Lag + Budget)
            # =========================
            elif product == "TOMATOES":
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks: continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())
                mid = (best_bid + best_ask) / 2.0
                
                # Ultra-Fast EMA (Tracks the random walk without lagging)
                t_ema = mid if t_ema is None else (mid * 0.2) + (t_ema * 0.8)
                fair = t_ema

                # 1. SNIPE ASKS
                for ask, vol in sorted(asks.items()):
                    if ask <= fair - 0.5 and buy_budget > 0:
                        qty = min(buy_budget, -vol)
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty

                # 2. SNIPE BIDS
                for bid, vol in sorted(bids.items(), reverse=True):
                    if bid >= fair + 0.5 and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty

                # 3. HEAVY INVENTORY PENNYING
                # Base offset is 1. We artificially warp the fair value based on inventory
                # to force the bot to exit positions rapidly.
                skew = (pos / LIMIT) * 3.0
                ideal_buy = int(fair - 1.0 - skew)
                ideal_sell = int(fair + 1.0 - skew + 0.99)
                
                # Try to front-run the competition, but respect our skewed margins
                my_bid = min(best_bid + 1, ideal_buy)
                my_ask = max(best_ask - 1, ideal_sell)

                # Safety Lock: Never cross our own passive orders
                if my_bid >= my_ask: 
                    my_bid = my_ask - 1

                if buy_budget > 0:
                    orders.append(Order(product, my_bid, buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            result[product] = orders

        return result, 0, str(t_ema) if t_ema else ""