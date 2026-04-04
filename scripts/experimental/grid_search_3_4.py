"""
Grid search for TOMATOES parameters in 3_4_v1.py strategy.
Searches over: skew_linear, skew_cubic, flatten_threshold, quote_offset.
EMERALDS logic is fixed (already optimal at ~7500/day).
"""

import math
import itertools
import time

from prosperity4bt.datamodel import TradingState, Order
from prosperity4bt.file_reader import PackageResourcesReader
from prosperity4bt.runner import run_backtest
from prosperity4bt.models import TradeMatchingMode


def make_trader(skew_linear, skew_cubic, flatten_thresh, quote_offset):
    """Factory: returns a Trader instance with the given TOMATOES params."""

    class Trader:
        LIMITS = {"EMERALDS": 80, "TOMATOES": 80}

        def run(self, state: TradingState):
            result = {}
            for product in state.order_depths:
                depth = state.order_depths[product]
                if not depth.buy_orders and not depth.sell_orders:
                    continue
                pos = state.position.get(product, 0)
                LIMIT = self.LIMITS.get(product, 80)
                bb = max(0, LIMIT - pos)
                sb = max(0, LIMIT + pos)

                if product == "EMERALDS":
                    result[product] = self._emeralds(product, depth, pos, LIMIT, bb, sb)
                else:
                    result[product] = self._tomatoes(product, depth, pos, LIMIT, bb, sb)
            return result, 0, ""

        def _emeralds(self, product, depth, pos, LIMIT, bb, sb):
            orders = []
            FAIR = 10000
            for ask, vol in sorted(depth.sell_orders.items()):
                if bb <= 0: break
                avail = min(bb, -vol)
                if ask < FAIR:
                    orders.append(Order(product, ask, avail)); bb -= avail
                elif ask == FAIR and pos < 0:
                    qty = min(avail, -pos)
                    if qty > 0: orders.append(Order(product, ask, qty)); bb -= qty
            for bid, vol in sorted(depth.buy_orders.items(), reverse=True):
                if sb <= 0: break
                avail = min(sb, vol)
                if bid > FAIR:
                    orders.append(Order(product, bid, -avail)); sb -= avail
                elif bid == FAIR and pos > 0:
                    qty = min(avail, pos)
                    if qty > 0: orders.append(Order(product, bid, -qty)); sb -= qty
            best_bid = max(depth.buy_orders) if depth.buy_orders else FAIR - 2
            best_ask = min(depth.sell_orders) if depth.sell_orders else FAIR + 2
            pf = pos / LIMIT
            my_bid = min(best_bid + 1, FAIR - 1)
            my_ask = max(best_ask - 1, FAIR + 1)
            if pf > 0.5: my_ask = FAIR + 1; my_bid = min(my_bid, FAIR - 2)
            elif pf < -0.5: my_bid = FAIR - 1; my_ask = max(my_ask, FAIR + 2)
            if my_bid >= my_ask: my_bid = my_ask - 1
            if bb > 0: orders.append(Order(product, my_bid, bb))
            if sb > 0: orders.append(Order(product, my_ask, -sb))
            return orders

        def _tomatoes(self, product, depth, pos, LIMIT, bb, sb):
            orders = []
            bids = depth.buy_orders
            asks = depth.sell_orders
            if not bids or not asks: return orders

            best_bid = max(bids)
            best_ask = min(asks)
            mid = (best_bid + best_ask) / 2.0

            norm = pos / LIMIT
            skew = norm * skew_linear + (norm ** 3) * skew_cubic
            fair = mid - skew

            # Sniping
            for ask, vol in sorted(asks.items()):
                if ask < fair and bb > 0:
                    qty = min(bb, -vol)
                    orders.append(Order(product, ask, qty)); bb -= qty
                else: break
            for bid, vol in sorted(bids.items(), reverse=True):
                if bid > fair and sb > 0:
                    qty = min(sb, vol)
                    orders.append(Order(product, bid, -qty)); sb -= qty
                else: break

            # Aggressive flatten
            if pos > LIMIT * flatten_thresh:
                for bid, vol in sorted(bids.items(), reverse=True):
                    if sb <= 0: break
                    qty = min(sb, vol)
                    orders.append(Order(product, bid, -qty)); sb -= qty
                bb = 0
            elif pos < -LIMIT * flatten_thresh:
                for ask, vol in sorted(asks.items()):
                    if bb <= 0: break
                    qty = min(bb, -vol)
                    orders.append(Order(product, ask, qty)); bb -= qty
                sb = 0

            # Passive quotes
            my_bid = best_bid + quote_offset
            my_ask = best_ask - quote_offset
            my_bid_f = my_bid - skew
            my_ask_f = my_ask - skew
            my_bid = math.floor(my_bid_f)
            my_ask = math.ceil(my_ask_f)
            if my_bid >= my_ask:
                my_bid = math.floor(mid - 1)
                my_ask = math.ceil(mid + 1)
                if pos > 0: my_ask = max(my_ask - 1, my_bid + 1)
                elif pos < 0: my_bid = min(my_bid + 1, my_ask - 1)
            if bb > 0: orders.append(Order(product, my_bid, bb))
            if sb > 0: orders.append(Order(product, my_ask, -sb))
            return orders

    return Trader()


def get_profit(result):
    last_ts = result.activity_logs[-1].timestamp
    return sum(row.columns[-1] for row in result.activity_logs if row.timestamp == last_ts)


def get_product_profit(result, product):
    last_ts = result.activity_logs[-1].timestamp
    return sum(row.columns[-1] for row in result.activity_logs
               if row.timestamp == last_ts and row.columns[2] == product)


def main():
    fr = PackageResourcesReader()
    tm = TradeMatchingMode.all

    # Parameter grid
    skew_linears = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    skew_cubics  = [0.0, 1.0, 2.0, 3.0, 4.0]
    flatten_ths  = [0.6, 0.7, 0.8, 0.9, 1.0]
    quote_offs   = [1, 2, 3]

    combos = list(itertools.product(skew_linears, skew_cubics, flatten_ths, quote_offs))
    total = len(combos)
    print(f"Grid search: {total} combinations x 2 days = {total*2} backtests")

    results = []
    t0 = time.time()

    for i, (sl, sc, ft, qo) in enumerate(combos):
        trader = make_trader(sl, sc, ft, qo)
        p1 = get_profit(run_backtest(trader, fr, 0, -1, False, tm, True, False))
        trader = make_trader(sl, sc, ft, qo)
        p2 = get_profit(run_backtest(trader, fr, 0, -2, False, tm, True, False))
        total_p = p1 + p2
        results.append((total_p, p1, p2, sl, sc, ft, qo))

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (total - i - 1)
            print(f"  [{i+1}/{total}] elapsed={elapsed:.0f}s eta={eta:.0f}s "
                  f"best so far: {max(r[0] for r in results):,.0f}")

    results.sort(key=lambda r: r[0], reverse=True)

    elapsed = time.time() - t0
    print(f"\nCompleted in {elapsed:.1f}s")
    print(f"\n{'Rank':>4}  {'Total':>8}  {'Day-1':>8}  {'Day-2':>8}  "
          f"{'skew_L':>6}  {'skew_C':>6}  {'flat':>5}  {'q_off':>5}")
    print("-" * 72)
    for rank, (total_p, p1, p2, sl, sc, ft, qo) in enumerate(results[:20], 1):
        print(f"{rank:4d}  {total_p:8,.0f}  {p1:8,.0f}  {p2:8,.0f}  "
              f"{sl:6.1f}  {sc:6.1f}  {ft:5.2f}  {qo:5d}")

    # Also show worst 5 for contrast
    print(f"\n--- Bottom 5 ---")
    for rank, (total_p, p1, p2, sl, sc, ft, qo) in enumerate(results[-5:], total - 4):
        print(f"{rank:4d}  {total_p:8,.0f}  {p1:8,.0f}  {p2:8,.0f}  "
              f"{sl:6.1f}  {sc:6.1f}  {ft:5.2f}  {qo:5d}")


if __name__ == "__main__":
    main()
