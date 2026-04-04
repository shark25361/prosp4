"""
Prosperity 4 — Universal Log Parser & Visualizer (Plotly)

Handles ALL log formats:
  1. Official .log  → single-line JSON with submissionId, activitiesLog, tradeHistory
  2. Official .json → JSON with round, profit, activitiesLog, graphLog, positions
  3. Backtester CSV  → semicolon/comma-separated activity rows

CMD:
    python tools/prosperity_log.py logs/35266.log
    python tools/prosperity_log.py logs/result.json
    python tools/prosperity_log.py logs/activity.csv
    python tools/prosperity_log.py logs/35266.log --product TOMATOES
    python tools/prosperity_log.py logs/35266.log --trades
    python tools/prosperity_log.py logs/35266.log --export out.csv

Jupyter:
    from tools.prosperity_log import ProsperityLog
    log = ProsperityLog.from_file("logs/35266.log")
    log.summary()
    log.trade_summary()
    log.plot_all()
    log.plot_product("TOMATOES")
    log.plot_trades()
"""

import sys
import json
import csv
import ast
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Dict
from collections import defaultdict

try:
    import numpy as np
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


@dataclass
class ActivityRow:
    day: int
    timestamp: int
    product: str
    bid1: Optional[int] = None; bv1: Optional[int] = None
    bid2: Optional[int] = None; bv2: Optional[int] = None
    bid3: Optional[int] = None; bv3: Optional[int] = None
    ask1: Optional[int] = None; av1: Optional[int] = None
    ask2: Optional[int] = None; av2: Optional[int] = None
    ask3: Optional[int] = None; av3: Optional[int] = None
    mid: float = 0.0; pnl: float = 0.0

    @property
    def spread(self):
        return self.ask1 - self.bid1 if self.ask1 and self.bid1 else None

    @property
    def wall_mid(self):
        b = self.bid2 if self.bid2 else self.bid1
        a = self.ask2 if self.ask2 else self.ask1
        return (b + a) / 2 if b and a else self.mid


@dataclass
class TradeRecord:
    timestamp: int
    buyer: str
    seller: str
    symbol: str
    price: float
    quantity: int
    currency: str = "XIRECS"

    @property
    def is_our_buy(self): return self.buyer == "SUBMISSION"
    @property
    def is_our_sell(self): return self.seller == "SUBMISSION"
    @property
    def is_ours(self): return self.is_our_buy or self.is_our_sell
    @property
    def side(self): return "BUY" if self.is_our_buy else ("SELL" if self.is_our_sell else "MARKET")


@dataclass
class GraphPoint:
    timestamp: int; value: float

@dataclass
class Position:
    symbol: str; quantity: int


class ProsperityLog:
    DARK_BG = "#0a0e17"; SURFACE = "#111827"; GRID = "rgba(255,255,255,0.04)"
    TEXT = "#e2e8f0"; MUTED = "#8892a8"
    COLORS = {"EMERALDS": "#22c55e", "TOMATOES": "#ef4444"}
    FALLBACK_COLORS = ["#6366f1", "#f59e0b", "#3b82f6", "#ec4899", "#14b8a6"]

    def __init__(self):
        self.profit: float = 0.0
        self.round: str = "0"
        self.status: str = ""
        self.submission_id: str = ""
        self.activities: List[ActivityRow] = []
        self.trades: List[TradeRecord] = []
        self.graph_log: List[GraphPoint] = []
        self.positions: List[Position] = []
        self._df = None; self._tdf = None

    @classmethod
    def from_file(cls, filepath: str) -> "ProsperityLog":
        path = Path(filepath)
        log = cls()
        text = path.read_text(encoding="utf-8")
        if text.strip().startswith("{"):
            log._parse_json(text)
        else:
            log._parse_csv(text)
        return log

    def _parse_json(self, text: str):
        data = json.loads(text)

        # Detect format: official .log vs .json
        self.submission_id = data.get("submissionId", "")
        self.profit = data.get("profit", 0)
        self.round = data.get("round", "0")
        self.status = data.get("status", "")

        for p in data.get("positions", []):
            self.positions.append(Position(p["symbol"], p["quantity"]))

        # Activities log (semicolon-separated string)
        act_text = data.get("activitiesLog", "")
        if act_text:
            self._parse_activities(act_text, ";")

        # Graph log (semicolon-separated string)
        graph_text = data.get("graphLog", "")
        if graph_text:
            for line in graph_text.strip().split("\n")[1:]:
                parts = line.split(";")
                if len(parts) >= 2:
                    self.graph_log.append(GraphPoint(int(parts[0]), float(parts[1])))

        # Trade history (list of dicts)
        for t in data.get("tradeHistory", []):
            self.trades.append(TradeRecord(
                timestamp=int(t.get("timestamp", 0)),
                buyer=t.get("buyer", ""),
                seller=t.get("seller", ""),
                symbol=t.get("symbol", ""),
                price=float(t.get("price", 0)),
                quantity=int(t.get("quantity", 0)),
                currency=t.get("currency", "XIRECS"),
            ))

        # Derive profit from activities if not in JSON
        if self.profit == 0 and self.activities:
            # Sum final PnL across all products
            last_ts = max(a.timestamp for a in self.activities)
            self.profit = sum(a.pnl for a in self.activities if a.timestamp == last_ts)

        # Sandbox logs (list of dicts or string)
        logs_raw = data.get("logs", "")
        if logs_raw and isinstance(logs_raw, str):
            try:
                logs_raw = ast.literal_eval(logs_raw)
            except:
                pass

    def _parse_csv(self, text: str):
        delim = ";" if ";" in text.split("\n")[0] else ","
        self._parse_activities(text, delim)
        if self.activities:
            last_ts = max(a.timestamp for a in self.activities)
            self.profit = sum(a.pnl for a in self.activities if a.timestamp == last_ts)

    def _parse_activities(self, text: str, delim: str):
        lines = text.strip().split("\n")
        for line in lines[1:]:
            cols = line.split(delim)
            if len(cols) < 16: continue
            si = lambda v: int(v) if v.strip() else None
            sf = lambda v: float(v) if v.strip() else 0.0
            try:
                self.activities.append(ActivityRow(
                    day=int(cols[0]), timestamp=int(cols[1]), product=cols[2].strip(),
                    bid1=si(cols[3]), bv1=si(cols[4]), bid2=si(cols[5]), bv2=si(cols[6]),
                    bid3=si(cols[7]), bv3=si(cols[8]),
                    ask1=si(cols[9]), av1=si(cols[10]), ask2=si(cols[11]), av2=si(cols[12]),
                    ask3=si(cols[13]), av3=si(cols[14]),
                    mid=sf(cols[15]), pnl=sf(cols[16]) if len(cols) > 16 else 0.0,
                ))
            except: continue

    @property
    def products(self): return sorted(set(a.product for a in self.activities))

    @property
    def our_trades(self): return [t for t in self.trades if t.is_ours]

    @property
    def df(self):
        if not HAS_PANDAS: raise ImportError("pandas required")
        if self._df is None:
            self._df = pd.DataFrame([{
                "day": a.day, "timestamp": a.timestamp, "product": a.product,
                "bid1": a.bid1, "bv1": a.bv1, "bid2": a.bid2, "bv2": a.bv2,
                "ask1": a.ask1, "av1": a.av1, "ask2": a.ask2, "av2": a.av2,
                "mid": a.mid, "pnl": a.pnl, "spread": a.spread, "wall_mid": a.wall_mid,
            } for a in self.activities])
        return self._df

    @property
    def trades_df(self):
        if not HAS_PANDAS: raise ImportError("pandas required")
        if self._tdf is None:
            self._tdf = pd.DataFrame([{
                "timestamp": t.timestamp, "side": t.side, "symbol": t.symbol,
                "price": t.price, "quantity": t.quantity, "buyer": t.buyer, "seller": t.seller,
            } for t in self.trades])
        return self._tdf

    def product_df(self, product): return self.df[self.df["product"] == product].copy()

    def _color(self, p, i=0): return self.COLORS.get(p, self.FALLBACK_COLORS[i % len(self.FALLBACK_COLORS)])

    @staticmethod
    def _rgba(hex_color, alpha):
        """Convert '#rrggbb' + alpha (0-1) to 'rgba(r,g,b,a)' for Plotly."""
        h = hex_color.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"

    def _layout(self, title="", height=400):
        return dict(template="plotly_dark", paper_bgcolor=self.DARK_BG, plot_bgcolor=self.SURFACE,
                    font=dict(color=self.TEXT, size=12), title=dict(text=title, font=dict(size=16)),
                    height=height, margin=dict(l=50, r=30, t=50, b=40),
                    xaxis=dict(gridcolor=self.GRID), yaxis=dict(gridcolor=self.GRID),
                    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)))

    # ── Summaries ─────────────────────────────────────────────

    def summary(self):
        print(f"\n{'='*60}")
        print(f"  PROSPERITY LOG")
        print(f"{'='*60}")
        if self.submission_id: print(f"  Submission:   {self.submission_id[:20]}...")
        if self.round != "0": print(f"  Round:        {self.round}")
        if self.status: print(f"  Status:       {self.status}")
        print(f"  Total PnL:    {self.profit:,.1f} XIRECs")
        print(f"  Activity rows: {len(self.activities)}")
        print(f"  Our trades:   {len(self.our_trades)}")
        print(f"  Products:     {', '.join(self.products)}")

        if self.positions:
            print(f"\n  Final positions:")
            for p in self.positions: print(f"    {p.symbol:>12s}: {p.quantity:>6d}")

        print(f"\n  Per-product PnL:")
        for product in self.products:
            rows = [a for a in self.activities if a.product == product]
            if rows:
                final = rows[-1].pnl
                spreads = [a.spread for a in rows if a.spread is not None]
                avg_sp = sum(spreads)/len(spreads) if spreads else 0
                print(f"    {product:>12s}: {final:>10,.1f}  avg_spread={avg_sp:.1f}")
        print(f"{'='*60}\n")

    def trade_summary(self):
        if not self.trades:
            print("  No trade data available.")
            return

        our = self.our_trades
        print(f"\n{'='*60}")
        print(f"  TRADE ANALYSIS — {len(our)} fills")
        print(f"{'='*60}")

        for product in self.products:
            pt = [t for t in our if t.symbol == product]
            if not pt: continue
            buys = [t for t in pt if t.is_our_buy]
            sells = [t for t in pt if t.is_our_sell]
            buy_qty = sum(t.quantity for t in buys)
            sell_qty = sum(t.quantity for t in sells)
            avg_buy = sum(t.price*t.quantity for t in buys)/buy_qty if buy_qty else 0
            avg_sell = sum(t.price*t.quantity for t in sells)/sell_qty if sell_qty else 0

            print(f"\n  {product}:")
            print(f"    Buys:  {len(buys):>4d} fills, {buy_qty:>5d} units, avg {avg_buy:>10,.1f}")
            print(f"    Sells: {len(sells):>4d} fills, {sell_qty:>5d} units, avg {avg_sell:>10,.1f}")
            if avg_buy > 0 and avg_sell > 0:
                print(f"    Avg edge: {avg_sell - avg_buy:>+.1f} per roundtrip")

            # Time distribution
            ts_list = [t.timestamp for t in pt]
            first, last = min(ts_list), max(ts_list)
            print(f"    First trade: ts={first}  Last: ts={last}")

        print(f"{'='*60}\n")

    def export_csv(self, filepath: str):
        if not HAS_PANDAS: raise ImportError("pandas required")
        self.df.to_csv(filepath, index=False)
        print(f"  Exported {len(self.df)} activity rows to {filepath}")

    def export_trades_csv(self, filepath: str):
        if not HAS_PANDAS: raise ImportError("pandas required")
        self.trades_df.to_csv(filepath, index=False)
        print(f"  Exported {len(self.trades_df)} trades to {filepath}")

    # ── Plotting ──────────────────────────────────────────────

    def plot_all(self):
        if not HAS_PLOTLY: raise ImportError("plotly required")
        self.plot_pnl()
        self.plot_orderbooks()
        if self.trades: self.plot_trades()
        self.plot_spreads()

    def plot_pnl(self):
        fig = go.Figure()
        if self.graph_log:
            fig.add_trace(go.Scatter(
                x=[g.timestamp for g in self.graph_log], y=[g.value for g in self.graph_log],
                name="Total", fill="tozeroy", line=dict(color="#6366f1", width=2),
                fillcolor="rgba(99,102,241,0.1)"))

        for i, p in enumerate(self.products):
            rows = [a for a in self.activities if a.product == p]
            fig.add_trace(go.Scatter(
                x=[a.timestamp for a in rows], y=[a.pnl for a in rows],
                name=p, line=dict(color=self._color(p, i), width=1.5)))

        fig.update_layout(**self._layout("PnL over time", 350))
        fig.show()

    def plot_orderbooks(self):
        n = len(self.products)
        fig = make_subplots(rows=1, cols=n, subplot_titles=self.products, horizontal_spacing=0.06)
        for i, p in enumerate(self.products, 1):
            rows = [a for a in self.activities if a.product == p]
            fig.add_trace(go.Scatter(x=[a.timestamp for a in rows], y=[a.mid for a in rows],
                name="mid", line=dict(color="#8892a8", width=1, dash="dot"), showlegend=(i==1)), row=1, col=i)
            fig.add_trace(go.Scatter(x=[a.timestamp for a in rows], y=[a.wall_mid for a in rows],
                name="wall mid", line=dict(color="#ffd740", width=1.2), showlegend=(i==1)), row=1, col=i)
            fig.add_trace(go.Scatter(x=[a.timestamp for a in rows if a.bid1], y=[a.bid1 for a in rows if a.bid1],
                name="bid1", line=dict(color="#3b82f6", width=0.8), showlegend=(i==1)), row=1, col=i)
            fig.add_trace(go.Scatter(x=[a.timestamp for a in rows if a.ask1], y=[a.ask1 for a in rows if a.ask1],
                name="ask1", line=dict(color="#ef4444", width=0.8), showlegend=(i==1)), row=1, col=i)

            # Overlay our trades
            pt = [t for t in self.our_trades if t.symbol == p]
            buys = [t for t in pt if t.is_our_buy]
            sells = [t for t in pt if t.is_our_sell]
            if buys:
                fig.add_trace(go.Scatter(x=[t.timestamp for t in buys], y=[t.price for t in buys],
                    mode="markers", name="our buys", marker=dict(color="#00e676", size=4, symbol="triangle-up"),
                    showlegend=(i==1)), row=1, col=i)
            if sells:
                fig.add_trace(go.Scatter(x=[t.timestamp for t in sells], y=[t.price for t in sells],
                    mode="markers", name="our sells", marker=dict(color="#ff5252", size=4, symbol="triangle-down"),
                    showlegend=(i==1)), row=1, col=i)

        layout = self._layout("Order book + our trades", 400)
        layout.pop("xaxis", None); layout.pop("yaxis", None)
        fig.update_layout(**layout)
        for i in range(1, n+1):
            fig.update_xaxes(gridcolor=self.GRID, row=1, col=i)
            fig.update_yaxes(gridcolor=self.GRID, row=1, col=i)
        fig.show()

    def plot_trades(self):
        """Trade analysis: position over time + trade size distribution."""
        n = len(self.products)
        fig = make_subplots(rows=2, cols=n,
            subplot_titles=[f"{p} — position" for p in self.products] + [f"{p} — trade sizes" for p in self.products],
            vertical_spacing=0.12, horizontal_spacing=0.06)

        for i, p in enumerate(self.products, 1):
            pt = sorted([t for t in self.our_trades if t.symbol == p], key=lambda t: t.timestamp)
            if not pt: continue

            # Position over time
            pos = 0; pos_ts = []; pos_vals = []
            for t in pt:
                pos += t.quantity if t.is_our_buy else -t.quantity
                pos_ts.append(t.timestamp); pos_vals.append(pos)

            fig.add_trace(go.Scatter(x=pos_ts, y=pos_vals, name=f"{p} pos",
                fill="tozeroy", line=dict(color=self._color(p, i-1), width=1.2),
                fillcolor=self._rgba(self._color(p, i-1), 0.08), showlegend=False), row=1, col=i)
            fig.add_hline(y=0, line_dash="dot", line_color="#556b8a", row=1, col=i)
            fig.add_hline(y=80, line_dash="dash", line_color="#ff5252", opacity=0.3, row=1, col=i)
            fig.add_hline(y=-80, line_dash="dash", line_color="#ff5252", opacity=0.3, row=1, col=i)

            # Trade size histogram
            buy_sizes = [t.quantity for t in pt if t.is_our_buy]
            sell_sizes = [t.quantity for t in pt if t.is_our_sell]
            if buy_sizes:
                fig.add_trace(go.Histogram(x=buy_sizes, name="buy qty", marker_color="rgba(0,230,118,0.53)",
                    showlegend=(i==1)), row=2, col=i)
            if sell_sizes:
                fig.add_trace(go.Histogram(x=sell_sizes, name="sell qty", marker_color="rgba(255,82,82,0.53)",
                    showlegend=(i==1)), row=2, col=i)

        layout = self._layout("Trade analysis", 500)
        layout.pop("xaxis", None); layout.pop("yaxis", None)
        fig.update_layout(**layout)
        fig.show()

    def plot_spreads(self):
        n = len(self.products)
        fig = make_subplots(rows=1, cols=n, subplot_titles=[f"{p} spread" for p in self.products], horizontal_spacing=0.06)
        for i, p in enumerate(self.products, 1):
            rows = [a for a in self.activities if a.product == p]
            spreads = [a.spread for a in rows if a.spread is not None]
            if spreads:
                fig.add_trace(go.Histogram(x=spreads, name=p, marker_color=self._rgba(self._color(p, i-1), 0.53),
                    showlegend=False), row=1, col=i)
                avg_s = sum(spreads)/len(spreads)
                fig.add_vline(x=avg_s, line_dash="dash", line_color="#ffd740",
                    annotation_text=f"avg={avg_s:.1f}", annotation_font_color="#ffd740", row=1, col=i)
        layout = self._layout("Spread distribution", 300)
        layout.pop("xaxis", None); layout.pop("yaxis", None)
        fig.update_layout(**layout)
        fig.show()

    def plot_product(self, product: str):
        rows = [a for a in self.activities if a.product == product]
        if not rows: print(f"No data for {product}"); return
        pt = sorted([t for t in self.our_trades if t.symbol == product], key=lambda t: t.timestamp)

        fig = make_subplots(rows=3, cols=1,
            subplot_titles=[f"{product} — order book + trades", f"{product} — PnL", f"{product} — position"],
            row_heights=[0.4, 0.3, 0.3], vertical_spacing=0.08)

        # Panel 1: OB + trades
        fig.add_trace(go.Scatter(x=[a.timestamp for a in rows], y=[a.mid for a in rows],
            name="mid", line=dict(color="#8892a8", width=1, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=[a.timestamp for a in rows], y=[a.wall_mid for a in rows],
            name="wall mid", line=dict(color="#ffd740", width=1.5)), row=1, col=1)
        fig.add_trace(go.Scatter(x=[a.timestamp for a in rows if a.bid1], y=[a.bid1 for a in rows if a.bid1],
            name="bid1", line=dict(color="#3b82f6", width=0.7)), row=1, col=1)
        fig.add_trace(go.Scatter(x=[a.timestamp for a in rows if a.ask1], y=[a.ask1 for a in rows if a.ask1],
            name="ask1", line=dict(color="#ef4444", width=0.7)), row=1, col=1)

        buys = [t for t in pt if t.is_our_buy]
        sells = [t for t in pt if t.is_our_sell]
        if buys:
            fig.add_trace(go.Scatter(x=[t.timestamp for t in buys], y=[t.price for t in buys],
                mode="markers", name="BUY", marker=dict(color="#00e676", size=5, symbol="triangle-up"),
                text=[f"qty={t.quantity}" for t in buys], hoverinfo="text+y"), row=1, col=1)
        if sells:
            fig.add_trace(go.Scatter(x=[t.timestamp for t in sells], y=[t.price for t in sells],
                mode="markers", name="SELL", marker=dict(color="#ff5252", size=5, symbol="triangle-down"),
                text=[f"qty={t.quantity}" for t in sells], hoverinfo="text+y"), row=1, col=1)

        # Panel 2: PnL
        fig.add_trace(go.Scatter(x=[a.timestamp for a in rows], y=[a.pnl for a in rows],
            name="PnL", fill="tozeroy", line=dict(color="#6366f1", width=1.5),
            fillcolor="rgba(99,102,241,0.1)"), row=2, col=1)

        # Panel 3: Position
        if pt:
            pos = 0; pts = []; pvs = []
            for t in pt:
                pos += t.quantity if t.is_our_buy else -t.quantity
                pts.append(t.timestamp); pvs.append(pos)
            fig.add_trace(go.Scatter(x=pts, y=pvs, name="position",
                fill="tozeroy", line=dict(color="#18ffff", width=1.2),
                fillcolor="rgba(24,255,255,0.08)"), row=3, col=1)
            fig.add_hline(y=80, line_dash="dash", line_color="#ff5252", opacity=0.3, row=3, col=1)
            fig.add_hline(y=-80, line_dash="dash", line_color="#ff5252", opacity=0.3, row=3, col=1)

        layout = self._layout(f"{product} — deep dive", 750)
        layout.pop("xaxis", None); layout.pop("yaxis", None)
        fig.update_layout(**layout)
        for r in range(1, 4):
            fig.update_xaxes(gridcolor=self.GRID, row=r, col=1)
            fig.update_yaxes(gridcolor=self.GRID, row=r, col=1)
        fig.show()


# ── CLI ───────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python prosperity_log.py <logfile> [--product X] [--trades] [--export out.csv]")
        sys.exit(1)

    filepath = sys.argv[1]
    log = ProsperityLog.from_file(filepath)
    flags = sys.argv[2:]

    product_filter = None; do_trades = False; export_path = None; export_trades = None
    for i, arg in enumerate(flags):
        if arg == "--product" and i+1 < len(flags): product_filter = flags[i+1]
        if arg == "--trades": do_trades = True
        if arg == "--export" and i+1 < len(flags): export_path = flags[i+1]
        if arg == "--export-trades" and i+1 < len(flags): export_trades = flags[i+1]

    log.summary()
    if do_trades: log.trade_summary()
    if product_filter: log.product_summary(product_filter) if hasattr(log, 'product_summary') else None
    if export_path: log.export_csv(export_path)
    if export_trades: log.export_trades_csv(export_trades)


if __name__ == "__main__":
    main()