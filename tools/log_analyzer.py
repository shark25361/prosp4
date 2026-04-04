"""
IMC Prosperity 4 — Log Analyzer Toolkit
Parses backtester logs and generates analysis reports.

Usage:
    python tools/log_analyzer.py backtests/2026-04-03_14-28-13.log
    python tools/log_analyzer.py backtests/2026-04-03_14-28-13.log --product EMERALDS
    python tools/log_analyzer.py backtests/2026-04-03_14-28-13.log --export csv
"""

import sys
import json
import re
import csv
from collections import defaultdict
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


# =====================================================================
#  Data Models
# =====================================================================

@dataclass
class TradeRecord:
    timestamp: int
    buyer: str
    seller: str
    symbol: str
    price: int
    quantity: int

    @property
    def is_our_buy(self) -> bool:
        return self.buyer == "SUBMISSION"

    @property
    def is_our_sell(self) -> bool:
        return self.seller == "SUBMISSION"

    @property
    def is_ours(self) -> bool:
        return self.is_our_buy or self.is_our_sell

    @property
    def side(self) -> str:
        if self.is_our_buy:
            return "BUY"
        elif self.is_our_sell:
            return "SELL"
        return "MARKET"


@dataclass
class ActivityRow:
    day: int
    timestamp: int
    product: str
    bid_prices: list
    bid_volumes: list
    ask_prices: list
    ask_volumes: list
    mid_price: float
    pnl: float


@dataclass
class AnalysisReport:
    product: str
    total_pnl: float = 0.0
    num_trades: int = 0
    num_buys: int = 0
    num_sells: int = 0
    total_buy_qty: int = 0
    total_sell_qty: int = 0
    total_buy_cost: float = 0.0
    total_sell_revenue: float = 0.0
    avg_buy_price: float = 0.0
    avg_sell_price: float = 0.0
    avg_edge_buy: float = 0.0
    avg_edge_sell: float = 0.0
    max_position: int = 0
    min_position: int = 0
    position_at_end: int = 0
    pnl_timeline: list = field(default_factory=list)
    position_timeline: list = field(default_factory=list)
    trade_timestamps: list = field(default_factory=list)


# =====================================================================
#  Parser
# =====================================================================

class LogParser:
    """Parses backtester .log files into structured data."""

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.raw = Path(filepath).read_text(encoding="utf-8")
        self.trades: list[TradeRecord] = []
        self.activities: list[ActivityRow] = []
        self.sandbox_logs: list[dict] = []

    def parse(self):
        self._parse_trades()
        self._parse_activities()
        return self

    def _parse_trades(self):
        """Extract Trade History section."""
        match = re.search(r"Trade History:\s*\[(.+?)\]", self.raw, re.DOTALL)
        if not match:
            return

        # Fix trailing commas for valid JSON
        trades_text = "[" + match.group(1) + "]"
        trades_text = re.sub(r",\s*([}\]])", r"\1", trades_text)

        try:
            trades_json = json.loads(trades_text)
        except json.JSONDecodeError:
            # Fallback: parse line by line
            trades_json = self._parse_trades_manual(match.group(1))

        for t in trades_json:
            self.trades.append(TradeRecord(
                timestamp=int(t.get("timestamp", 0)),
                buyer=t.get("buyer", ""),
                seller=t.get("seller", ""),
                symbol=t.get("symbol", ""),
                price=int(t.get("price", 0)),
                quantity=int(t.get("quantity", 0)),
            ))

    def _parse_trades_manual(self, text: str) -> list:
        """Manual JSON-object extraction fallback."""
        objects = []
        for block in re.finditer(r"\{([^}]+)\}", text):
            obj = {}
            for pair in re.finditer(r'"(\w+)"\s*:\s*("([^"]*)"|(\d+))', block.group(1)):
                key = pair.group(1)
                val = pair.group(3) if pair.group(3) is not None else int(pair.group(4))
                obj[key] = val
            if obj:
                objects.append(obj)
        return objects

    def _parse_activities(self):
        """Extract Activities log CSV section."""
        match = re.search(r"Activities log:\s*\n(.+?)(?:\n\n|\nTrade History:|\Z)", self.raw, re.DOTALL)
        if not match:
            return

        lines = match.group(1).strip().split("\n")
        if len(lines) < 2:
            return

        # Skip header
        for line in lines[1:]:
            cols = line.split(";")
            if len(cols) < 16:
                continue

            def safe_int_list(indices):
                vals = []
                for i in indices:
                    if i < len(cols) and cols[i].strip():
                        vals.append(int(cols[i]))
                return vals

            self.activities.append(ActivityRow(
                day=int(cols[0]),
                timestamp=int(cols[1]),
                product=cols[2],
                bid_prices=safe_int_list([3, 5, 7]),
                bid_volumes=safe_int_list([4, 6, 8]),
                ask_prices=safe_int_list([9, 11, 13]),
                ask_volumes=safe_int_list([10, 12, 14]),
                mid_price=float(cols[15]),
                pnl=float(cols[16]) if len(cols) > 16 and cols[16].strip() else 0.0,
            ))


# =====================================================================
#  Analyzer
# =====================================================================

class LogAnalyzer:
    """Generates analysis from parsed log data."""

    def __init__(self, parser: LogParser):
        self.parser = parser
        self.our_trades = [t for t in parser.trades if t.is_ours]
        self.market_trades = [t for t in parser.trades if not t.is_ours]

        # Build mid price lookup: (timestamp, product) -> mid_price
        self.mid_prices = {}
        for a in parser.activities:
            self.mid_prices[(a.timestamp, a.product)] = a.mid_price

        # Build PnL timeline per product
        self.pnl_by_product = defaultdict(list)
        for a in parser.activities:
            self.pnl_by_product[a.product].append((a.timestamp, a.pnl))

    def analyze_product(self, product: str) -> AnalysisReport:
        report = AnalysisReport(product=product)
        trades = [t for t in self.our_trades if t.symbol == product]
        report.num_trades = len(trades)

        position = 0
        for t in sorted(trades, key=lambda x: x.timestamp):
            mid = self.mid_prices.get((t.timestamp, t.symbol), t.price)

            if t.is_our_buy:
                report.num_buys += 1
                report.total_buy_qty += t.quantity
                report.total_buy_cost += t.price * t.quantity
                report.avg_edge_buy += (mid - t.price) * t.quantity
                position += t.quantity
            elif t.is_our_sell:
                report.num_sells += 1
                report.total_sell_qty += t.quantity
                report.total_sell_revenue += t.price * t.quantity
                report.avg_edge_sell += (t.price - mid) * t.quantity
                position -= t.quantity

            report.max_position = max(report.max_position, position)
            report.min_position = min(report.min_position, position)
            report.position_timeline.append((t.timestamp, position))
            report.trade_timestamps.append(t.timestamp)

        report.position_at_end = position

        if report.total_buy_qty > 0:
            report.avg_buy_price = report.total_buy_cost / report.total_buy_qty
            report.avg_edge_buy /= report.total_buy_qty
        if report.total_sell_qty > 0:
            report.avg_sell_price = report.total_sell_revenue / report.total_sell_qty
            report.avg_edge_sell /= report.total_sell_qty

        # PnL from activities
        pnl_entries = self.pnl_by_product.get(product, [])
        if pnl_entries:
            report.total_pnl = pnl_entries[-1][1]
            report.pnl_timeline = pnl_entries

        return report

    def analyze_all(self) -> dict[str, AnalysisReport]:
        products = sorted(set(t.symbol for t in self.our_trades))
        return {p: self.analyze_product(p) for p in products}

    def detect_bot_patterns(self, product: str = None) -> list[dict]:
        """Look for Olivia-style patterns: trades at daily extremes."""
        trades = self.market_trades
        if product:
            trades = [t for t in trades if t.symbol == product]

        # Group by symbol
        by_symbol = defaultdict(list)
        for t in trades:
            by_symbol[t.symbol].append(t)

        patterns = []
        for sym, sym_trades in by_symbol.items():
            # Get price range
            prices = [t.price for t in sym_trades]
            if not prices:
                continue

            daily_min = min(prices)
            daily_max = max(prices)

            # Find trades at extremes
            min_trades = [t for t in sym_trades if t.price == daily_min]
            max_trades = [t for t in sym_trades if t.price == daily_max]

            # Check for consistent quantity at extremes
            min_qtys = [t.quantity for t in min_trades]
            max_qtys = [t.quantity for t in max_trades]

            if min_trades or max_trades:
                patterns.append({
                    "symbol": sym,
                    "daily_min": daily_min,
                    "daily_max": daily_max,
                    "trades_at_min": len(min_trades),
                    "trades_at_max": len(max_trades),
                    "min_quantities": min_qtys,
                    "max_quantities": max_qtys,
                    "min_buyers": list(set(t.buyer for t in min_trades)),
                    "max_sellers": list(set(t.seller for t in max_trades)),
                })

        return patterns


# =====================================================================
#  Printer
# =====================================================================

def print_report(report: AnalysisReport):
    print(f"\n{'='*60}")
    print(f"  {report.product}")
    print(f"{'='*60}")
    print(f"  Total PnL:          {report.total_pnl:>12,.0f} XIRECs")
    print(f"  Total trades:       {report.num_trades:>12d}")
    print(f"  Buys:               {report.num_buys:>12d}  (qty: {report.total_buy_qty})")
    print(f"  Sells:              {report.num_sells:>12d}  (qty: {report.total_sell_qty})")
    print(f"  Avg buy price:      {report.avg_buy_price:>12.1f}")
    print(f"  Avg sell price:     {report.avg_sell_price:>12.1f}")
    print(f"  Avg edge (buy):     {report.avg_edge_buy:>12.2f}")
    print(f"  Avg edge (sell):    {report.avg_edge_sell:>12.2f}")
    print(f"  Max position:       {report.max_position:>12d}")
    print(f"  Min position:       {report.min_position:>12d}")
    print(f"  End position:       {report.position_at_end:>12d}")
    print()


def print_bot_patterns(patterns: list[dict]):
    if not patterns:
        print("\n  No notable bot patterns detected.")
        return

    print(f"\n{'='*60}")
    print(f"  BOT PATTERN DETECTION")
    print(f"{'='*60}")
    for p in patterns:
        print(f"\n  {p['symbol']}:")
        print(f"    Price range: {p['daily_min']} — {p['daily_max']}")
        print(f"    Trades at min: {p['trades_at_min']}  quantities: {p['min_quantities'][:5]}")
        print(f"    Trades at max: {p['trades_at_max']}  quantities: {p['max_quantities'][:5]}")
        if p['min_buyers']:
            print(f"    Min buyers: {p['min_buyers'][:5]}")
        if p['max_sellers']:
            print(f"    Max sellers: {p['max_sellers'][:5]}")


def export_csv(reports: dict, filepath: str):
    """Export trade-level data to CSV for analysis in notebooks."""
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["product", "metric", "value"])
        for product, r in reports.items():
            writer.writerow([product, "total_pnl", r.total_pnl])
            writer.writerow([product, "num_trades", r.num_trades])
            writer.writerow([product, "num_buys", r.num_buys])
            writer.writerow([product, "num_sells", r.num_sells])
            writer.writerow([product, "avg_buy_price", r.avg_buy_price])
            writer.writerow([product, "avg_sell_price", r.avg_sell_price])
            writer.writerow([product, "avg_edge_buy", r.avg_edge_buy])
            writer.writerow([product, "avg_edge_sell", r.avg_edge_sell])
            writer.writerow([product, "max_position", r.max_position])
            writer.writerow([product, "min_position", r.min_position])
    print(f"  Exported to {filepath}")


# =====================================================================
#  CLI
# =====================================================================

def main():
    if len(sys.argv) < 2:
        print("Usage: python log_analyzer.py <logfile> [--product PRODUCT] [--export csv]")
        sys.exit(1)

    filepath = sys.argv[1]
    product_filter = None
    do_export = False

    for i, arg in enumerate(sys.argv[2:], 2):
        if arg == "--product" and i + 1 < len(sys.argv):
            product_filter = sys.argv[i + 1]
        if arg == "--export" and i + 1 < len(sys.argv) and sys.argv[i + 1] == "csv":
            do_export = True

    print(f"\nParsing: {filepath}")
    parser = LogParser(filepath).parse()
    analyzer = LogAnalyzer(parser)

    print(f"  Found {len(parser.trades)} trades, {len(parser.activities)} activity rows")
    print(f"  Our trades: {len(analyzer.our_trades)}  |  Market trades: {len(analyzer.market_trades)}")

    reports = analyzer.analyze_all()

    if product_filter:
        if product_filter in reports:
            print_report(reports[product_filter])
        else:
            print(f"  Product '{product_filter}' not found. Available: {list(reports.keys())}")
    else:
        total_pnl = 0
        for product, report in reports.items():
            print_report(report)
            total_pnl += report.total_pnl
        print(f"{'='*60}")
        print(f"  TOTAL PnL: {total_pnl:>12,.0f} XIRECs")
        print(f"{'='*60}")

    # Bot pattern detection
    patterns = analyzer.detect_bot_patterns()
    print_bot_patterns(patterns)

    if do_export:
        out_path = filepath.replace(".log", "_analysis.csv")
        export_csv(reports, out_path)


if __name__ == "__main__":
    main()