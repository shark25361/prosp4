from typing import List, Dict, Any

try:
    from datamodel import OrderDepth, TradingState, Order # pyright: ignore[reportMissingImports]
except ImportError:
    from prosperity4bt.datamodel import OrderDepth, TradingState, Order

class Trader:
    def run(self, state: TradingState):
        result = {}
        # Zero-Lag Memory for Tomato EMA
        t_ema = float(state.traderData) if state.traderData else None
        
        for product in ["EMERALDS", "TOMATOES"]:
            if product not in state.order_depths: continue
            
            depth = state.order_depths[product]
            orders = []
            pos = state.position.get(product, 0)
            LIMIT = 80
            
            # ==========================================
            # 🛡️ THE BUDGET LOCK (Engine Safety)
            # ==========================================
            buy_budget = max(0, LIMIT - pos)
            sell_budget = max(0, LIMIT + pos)

            # =========================
            # 🟢 EMERALDS (High-Velocity Churn & Flatten)
            # =========================
            if product == "EMERALDS":
                # 1. SNIPE ASKS
                for ask, vol in sorted(depth.sell_orders.items()):
                    if ask < 10000 and buy_budget > 0:
                        qty = min(buy_budget, -vol) # vol is negative
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty
                
                # 2. SNIPE BIDS
                for bid, vol in sorted(depth.buy_orders.items(), reverse=True):
                    if bid > 10000 and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty
                
                # 3. ZERO-PROFIT FLATTEN (Keep the 80-unit limit open)
                if pos > 0 and sell_budget > 0:
                    orders.append(Order(product, 10000, -pos))
                    sell_budget -= pos
                elif pos < 0 and buy_budget > 0:
                    orders.append(Order(product, 10000, abs(pos)))
                    buy_budget -= abs(pos)

                # 4. PASSIVE QUEUE JUMPING (Capture 2-tick spread)
                best_bid = max(depth.buy_orders.keys()) if depth.buy_orders else 9998
                best_ask = min(depth.sell_orders.keys()) if depth.sell_orders else 10002
                
                my_bid = min(best_bid + 1, 9999)
                my_ask = max(best_ask - 1, 10001)

                if buy_budget > 0:
                    orders.append(Order(product, my_bid, buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            # =========================
            # 🔴 TOMATOES (Deep Book + Cubic Skew)
            # =========================
            elif product == "TOMATOES":
                bids = depth.buy_orders
                asks = depth.sell_orders
                if not bids or not asks: continue

                best_bid = max(bids.keys())
                best_ask = min(asks.keys())

                # 1. DEEP-BOOK VWAP (Center of Gravity)
                total_bid_vol = sum(bids.values())
                total_ask_vol = sum(-v for v in asks.values())
                
                bid_vwap = sum(p * v for p, v in bids.items()) / total_bid_vol if total_bid_vol > 0 else best_bid
                ask_vwap = sum(p * -v for p, v in asks.items()) / total_ask_vol if total_ask_vol > 0 else best_ask
                
                # Volume-weighted Micro-Price
                vwap_micro = (bid_vwap * total_ask_vol + ask_vwap * total_bid_vol) / (total_bid_vol + total_ask_vol)
                
                # Fast EMA of the VWAP
                t_ema = vwap_micro if t_ema is None else (vwap_micro * 0.2) + (t_ema * 0.8)
                
                # 2. CUBIC INVENTORY SKEW (The "Hockey Stick")
                # Stays calm near 0 inventory, panics near 80 limit.
                skew = ((pos / LIMIT) ** 3) * 4.0 
                fair = t_ema - skew

                # 3. ASYMMETRIC SNIPING (Taker Margin: 0.6)
                for ask, vol in sorted(asks.items()):
                    if ask <= fair - 0.6 and buy_budget > 0:
                        qty = min(buy_budget, -vol)
                        orders.append(Order(product, ask, qty))
                        buy_budget -= qty

                for bid, vol in sorted(bids.items(), reverse=True):
                    if bid >= fair + 0.6 and sell_budget > 0:
                        qty = min(sell_budget, vol)
                        orders.append(Order(product, bid, -qty))
                        sell_budget -= qty

                # 4. PASSIVE QUOTING (Maker Margin: 0.8)
                ideal_buy = int(fair - 0.8)
                ideal_sell = int(fair + 0.8 + 0.99) # +0.99 acts as a ceiling function for integers
                
                my_bid = min(best_bid + 1, ideal_buy)
                my_ask = max(best_ask - 1, ideal_sell)

                # Safety Lock: Never cross our own spread
                if my_bid >= my_ask: 
                    my_bid = my_ask - 1

                if buy_budget > 0:
                    orders.append(Order(product, my_bid, buy_budget))
                if sell_budget > 0:
                    orders.append(Order(product, my_ask, -sell_budget))

            result[product] = orders

        return result, 0, str(t_ema) if t_ema else ""