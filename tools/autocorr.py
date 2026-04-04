"""
Autocorrelation Analysis Tool — IMC Prosperity 4

Reads a prices CSV and computes return autocorrelations.
Tells you instantly: mean-reverting, trending, or random walk.

Usage:
    python tools/autocorr.py p4_data/round0/prices_round_0_day_-1.csv
    python tools/autocorr.py p4_data/round0/prices_round_0_day_-1.csv --product TOMATOES
"""

import sys
import numpy as np
from collections import defaultdict


def load_mid_prices(filepath: str) -> dict[str, list[float]]:
    """Parse prices CSV, return {product: [mid_prices]}."""
    prices = defaultdict(list)
    with open(filepath, "r") as f:
        lines = f.read().strip().split("\n")
    for line in lines[1:]:
        cols = line.split(";")
        if len(cols) < 16:
            continue
        product = cols[2]
        mid = float(cols[15])
        prices[product].append(mid)
    return dict(prices)


def compute_returns(prices: list[float]) -> np.ndarray:
    """Simple price differences (not log returns — prices are integers)."""
    p = np.array(prices)
    return np.diff(p)


def autocorrelation(x: np.ndarray, max_lag: int = 20) -> list[float]:
    """Compute autocorrelation for lags 1 through max_lag."""
    n = len(x)
    mean = np.mean(x)
    var = np.var(x)
    if var == 0:
        return [0.0] * max_lag

    acorrs = []
    for lag in range(1, max_lag + 1):
        if lag >= n:
            acorrs.append(0.0)
            continue
        c = np.mean((x[:n-lag] - mean) * (x[lag:] - mean))
        acorrs.append(c / var)
    return acorrs


def classify(acorrs: list[float]) -> str:
    """Classify the series based on lag-1 through lag-5 autocorrelation."""
    avg_short = np.mean(acorrs[:5])
    lag1 = acorrs[0]

    if lag1 < -0.1:
        return "MEAN-REVERTING (negative autocorr → quote around fair value)"
    elif lag1 > 0.1:
        return "TRENDING (positive autocorr → momentum / trend following)"
    else:
        return "RANDOM WALK (no significant autocorr → pure market making)"


def main():
    if len(sys.argv) < 2:
        print("Usage: python autocorr.py <prices_csv> [--product PRODUCT]")
        sys.exit(1)

    filepath = sys.argv[1]
    product_filter = None
    for i, arg in enumerate(sys.argv[2:], 2):
        if arg == "--product" and i + 1 < len(sys.argv):
            product_filter = sys.argv[i + 1]

    prices = load_mid_prices(filepath)

    # 95% confidence bound for significance
    products = [product_filter] if product_filter else sorted(prices.keys())

    for product in products:
        if product not in prices:
            print(f"Product '{product}' not found. Available: {list(prices.keys())}")
            continue

        p = prices[product]
        returns = compute_returns(p)
        n = len(returns)
        conf = 1.96 / np.sqrt(n)

        acorrs = autocorrelation(returns, max_lag=20)
        classification = classify(acorrs)

        print(f"\n{'='*55}")
        print(f"  {product}  ({n} returns)")
        print(f"  Classification: {classification}")
        print(f"  95% confidence bound: ±{conf:.4f}")
        print(f"{'='*55}")
        print(f"  {'Lag':>4s}  {'Autocorr':>10s}  {'Significant':>12s}  {'Visual'}")
        print(f"  {'---':>4s}  {'--------':>10s}  {'-----------':>12s}  {'------'}")

        for lag, ac in enumerate(acorrs, 1):
            sig = "***" if abs(ac) > conf else ""
            bar_len = int(abs(ac) * 40)
            bar_char = "+" if ac > 0 else "-"
            bar = bar_char * bar_len
            print(f"  {lag:>4d}  {ac:>10.4f}  {sig:>12s}  {bar}")

        # Summary stats
        print(f"\n  Price range: {min(p):.0f} — {max(p):.0f}")
        print(f"  Mean return: {np.mean(returns):.4f}")
        print(f"  Std return:  {np.std(returns):.4f}")
        print(f"  Avg |return|: {np.mean(np.abs(returns)):.4f}")


if __name__ == "__main__":
    main()