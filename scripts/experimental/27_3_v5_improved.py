from typing import List, Dict, Any

try:
    from datamodel import OrderDepth, TradingState, Order # type: ignore
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order

class Trader:
    def run(self, state: TradingState):
        result = {}
        # Zero-Lag Memory
        t_ema = float(state.traderData) if state.traderData else None
        
        for product in ["EMERALDS", "TOMATOES"]:
            if product not in state.order_depths: continue
            
            depth = state.order_depths[product]
            orders = []
            pos = state.position.get(product, 0)
            LIMIT = 80
            
            # 🛡️ THE BUDGET LOCK (The 2467 Engine)
            buy_budget = max(0, LIMIT - pos)
            sell_budget = max(0, LIMIT + pos)

            # =========================
            # 🟢 EMERALDS (Strict 2-Tick Margin)
            # =========================
            if product == "EMERALDS":
                # 1. SNIPE ASKS
                for ask, vol in sorted(depth.sell_orders.items()):
                    if ask < 10000 and buy_budget > 0:
                        qty = min(buy_budget, -vol)
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty
                
                # 2. SNIPE BIDS
                for bid, vol in sorted(depth.buy_orders.items(), reverse=True):
                    if bid > 10000 and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty
                
                # 3. PASSIVE QUEUE JUMPING (Capture the full 2-tick spread)
                best_bid = max(depth.buy_orders.keys()) if depth.buy_orders else 9998
                best_ask = min(depth.sell_orders.keys()) if depth.sell_orders else 10002
                
                my_bid = min(best_bid + 1, 9999)
                my_ask = max(best_ask - 1, 10001)

                if buy_budget > 0:
                    orders.append(Order(product, my_bid, buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            # =========================
            # 🔴 TOMATOES (Micro-Price + 3.0 Skew + 0.4 Snipe)
            # =========================
            elif product == "TOMATOES":
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks: continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())
                
                # Micro-Price Calculation
                sorted_bids = sorted(bids.items(), reverse=True)
                sorted_asks = sorted(asks.items())
                b_bid, bid_vol = sorted_bids[0]
                b_ask, ask_vol = sorted_asks[0]
                ask_vol = -ask_vol 

                mid = (b_bid * ask_vol + b_ask * bid_vol) / (bid_vol + ask_vol)
                
                # Ultra-Fast EMA
                t_ema = mid if t_ema is None else (mid * 0.2) + (t_ema * 0.8)
                
                # Heavy Inventory Pennying (3.0 Skew)
                skew = (pos / LIMIT) * 3.0
                fair = t_ema - skew

                # 1. SNIPE ASKS (0.4 Margin)
                for ask, vol in sorted(asks.items()):
                    if ask <= fair - 0.5 and buy_budget > 0:
                        qty = min(buy_budget, -vol)
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty

                # 2. SNIPE BIDS (0.4 Margin)
                for bid, vol in sorted(bids.items(), reverse=True):
                    if bid >= fair + 0.5 and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty

                # 3. QUEUE JUMPING
                ideal_buy = int(fair - 1.0)
                ideal_sell = int(fair + 1.0 + 0.99)
                
                my_bid = min(best_bid + 1, ideal_buy)
                my_ask = max(best_ask - 1, ideal_sell)

                # Safety Lock
                if my_bid >= my_ask: 
                    my_bid = my_ask - 1

                if buy_budget > 0:
                    orders.append(Order(product, my_bid, buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            result[product] = orders

        return result, 0, str(t_ema) if t_ema else ""