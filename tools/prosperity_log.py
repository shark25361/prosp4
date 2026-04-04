"""
Prosperity 4 — Official Log Parser & Visualizer (Plotly)

CMD:
    python tools/prosperity_log.py logs/result.json
    python tools/prosperity_log.py logs/result.json --product TOMATOES
    python tools/prosperity_log.py logs/result.json --export out.csv

Jupyter:
    from tools.prosperity_log import ProsperityLog
    log = ProsperityLog.from_file("logs/result.json")
    log.summary()
    log.plot_all()
    log.plot_product("TOMATOES")
"""

import sys
import json
import csv
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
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


# =====================================================================
#  Data structures
# =====================================================================

@dataclass
class ActivityRow:
    day: int
    timestamp: int
    product: str
    bid1: Optional[int] = None
    bv1: Optional[int] = None
    bid2: Optional[int] = None
    bv2: Optional[int] = None
    bid3: Optional[int] = None
    bv3: Optional[int] = None
    ask1: Optional[int] = None
    av1: Optional[int] = None
    ask2: Optional[int] = None
    av2: Optional[int] = None
    ask3: Optional[int] = None
    av3: Optional[int] = None
    mid: float = 0.0
    pnl: float = 0.0

    @property
    def spread(self):
        if self.ask1 and self.bid1:
            return self.ask1 - self.bid1
        return None

    @property
    def wall_mid(self):
        b = self.bid2 if self.bid2 else self.bid1
        a = self.ask2 if self.ask2 else self.ask1
        if b and a:
            return (b + a) / 2
        return self.mid


@dataclass
class GraphPoint:
    timestamp: int
    value: float


@dataclass
class Position:
    symbol: str
    quantity: int


# =====================================================================
#  Main parser class
# =====================================================================

class ProsperityLog:
    DARK_BG = "#0a0e17"
    SURFACE = "#111827"
    GRID = "rgba(255,255,255,0.04)"
    TEXT = "#e2e8f0"
    MUTED = "#8892a8"
    COLORS = {"EMERALDS": "#22c55e", "TOMATOES": "#ef4444"}
    FALLBACK_COLORS = ["#6366f1", "#f59e0b", "#3b82f6", "#ec4899", "#14b8a6"]

    def __init__(self):
        self.profit: float = 0.0
        self.round: str = "0"
        self.status: str = ""
        self.activities: list[ActivityRow] = []
        self.graph_log: list[GraphPoint] = []
        self.positions: list[Position] = []
        self._df = None

    @classmethod
    def from_file(cls, filepath: str) -> "ProsperityLog":
        path = Path(filepath)
        log = cls()
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".json" or text.strip().startswith("{"):
            log._parse_json(text)
        else:
            log._parse_csv(text)
        return log

    @classmethod
    def from_string(cls, text: str, fmt: str = "auto") -> "ProsperityLog":
        log = cls()
        if fmt == "json" or (fmt == "auto" and text.strip().startswith("{")):
            log._parse_json(text)
        else:
            log._parse_csv(text)
        return log

    def _parse_json(self, text: str):
        data = json.loads(text)
        self.profit = data.get("profit", 0)
        self.round = data.get("round", "0")
        self.status = data.get("status", "")
        for p in data.get("positions", []):
            self.positions.append(Position(p["symbol"], p["quantity"]))
        act_text = data.get("activitiesLog", "")
        if act_text:
            self._parse_activities(act_text, ";")
        graph_text = data.get("graphLog", "")
        if graph_text:
            for line in graph_text.strip().split("\n")[1:]:
                parts = line.split(";")
                if len(parts) >= 2:
                    self.graph_log.append(GraphPoint(int(parts[0]), float(parts[1])))

    def _parse_csv(self, text: str):
        delim = ";" if ";" in text.split("\n")[0] else ","
        self._parse_activities(text, delim)
        if self.activities:
            self.profit = self.activities[-1].pnl

    def _parse_activities(self, text: str, delim: str):
        lines = text.strip().split("\n")
        for line in lines[1:]:
            cols = line.split(delim)
            if len(cols) < 16:
                continue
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
            except (ValueError, IndexError):
                continue

    @property
    def products(self) -> list[str]:
        return sorted(set(a.product for a in self.activities))

    @property
    def df(self):
        if not HAS_PANDAS:
            raise ImportError("pandas required")
        if self._df is None:
            rows = [{
                "day": a.day, "timestamp": a.timestamp, "product": a.product,
                "bid1": a.bid1, "bv1": a.bv1, "bid2": a.bid2, "bv2": a.bv2,
                "ask1": a.ask1, "av1": a.av1, "ask2": a.ask2, "av2": a.av2,
                "mid": a.mid, "pnl": a.pnl, "spread": a.spread, "wall_mid": a.wall_mid,
            } for a in self.activities]
            self._df = pd.DataFrame(rows)
        return self._df

    def product_df(self, product: str):
        return self.df[self.df["product"] == product].copy()

    def _color(self, product, idx=0):
        return self.COLORS.get(product, self.FALLBACK_COLORS[idx % len(self.FALLBACK_COLORS)])

    def _layout(self, title="", height=400):
        return dict(
            template="plotly_dark",
            paper_bgcolor=self.DARK_BG,
            plot_bgcolor=self.SURFACE,
            font=dict(color=self.TEXT, size=12),
            title=dict(text=title, font=dict(size=16)),
            height=height,
            margin=dict(l=50, r=30, t=50, b=40),
            xaxis=dict(gridcolor=self.GRID),
            yaxis=dict(gridcolor=self.GRID),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        )

    # ── Summary ───────────────────────────────────────────────

    def summary(self):
        print(f"\n{'='*55}")
        print(f"  PROSPERITY LOG — Round {self.round}")
        print(f"{'='*55}")
        print(f"  Status:       {self.status}")
        print(f"  Total PnL:    {self.profit:,.1f} XIRECs")
        print(f"  Timestamps:   {len(self.activities)}")
        print(f"  Products:     {', '.join(self.products)}")
        if self.positions:
            print(f"\n  Final positions:")
            for p in self.positions:
                print(f"    {p.symbol:>12s}: {p.quantity:>6d}")
        print(f"\n  Per-product PnL:")
        for product in self.products:
            rows = [a for a in self.activities if a.product == product]
            if rows:
                final_pnl = rows[-1].pnl
                spreads = [a.spread for a in rows if a.spread is not None]
                avg_spread = sum(spreads) / len(spreads) if spreads else 0
                print(f"    {product:>12s}: {final_pnl:>10,.1f}  avg_spread={avg_spread:.1f}")
        print(f"{'='*55}\n")

    def product_summary(self, product: str):
        rows = [a for a in self.activities if a.product == product]
        if not rows:
            print(f"  No data for {product}")
            return
        mids = [a.mid for a in rows]
        spreads = [a.spread for a in rows if a.spread is not None]
        pnls = [a.pnl for a in rows]
        print(f"\n  {product}")
        print(f"  {'─'*40}")
        print(f"  Ticks:        {len(rows)}")
        print(f"  Mid range:    {min(mids):.0f} — {max(mids):.0f}")
        if spreads:
            print(f"  Avg spread:   {sum(spreads)/len(spreads):.1f}")
        print(f"  Final PnL:    {pnls[-1]:,.1f}")
        print(f"  Max PnL:      {max(pnls):,.1f}")
        print(f"  Min PnL:      {min(pnls):,.1f}")

    def export_csv(self, filepath: str):
        if not HAS_PANDAS:
            raise ImportError("pandas required")
        self.df.to_csv(filepath, index=False)
        print(f"  Exported {len(self.df)} rows to {filepath}")

    # ── Plotly visualizations ─────────────────────────────────

    def plot_all(self):
        if not HAS_PLOTLY:
            raise ImportError("plotly required. pip install plotly")

        self.plot_pnl()
        self.plot_orderbooks()
        self.plot_spreads()

    def plot_pnl(self):
        """PnL curve — total + per product."""
        fig = go.Figure()

        if self.graph_log:
            ts = [g.timestamp for g in self.graph_log]
            vals = [g.value for g in self.graph_log]
            fig.add_trace(go.Scatter(
                x=ts, y=vals, name="Total", fill="tozeroy",
                line=dict(color="#6366f1", width=2),
                fillcolor="rgba(99,102,241,0.1)"
            ))

        for i, product in enumerate(self.products):
            rows = [a for a in self.activities if a.product == product]
            c = self._color(product, i)
            fig.add_trace(go.Scatter(
                x=[a.timestamp for a in rows],
                y=[a.pnl for a in rows],
                name=product, line=dict(color=c, width=1, dash="dash"), opacity=0.7
            ))

        fig.update_layout(**self._layout("PnL over time", 350))
        fig.update_xaxes(title_text="Timestamp")
        fig.update_yaxes(title_text="XIRECs")
        fig.show()

    def plot_orderbooks(self):
        """Order book — mid, bid, ask, wall levels per product."""
        n = len(self.products)
        fig = make_subplots(rows=1, cols=n, subplot_titles=self.products,
                           horizontal_spacing=0.06)

        for i, product in enumerate(self.products, 1):
            rows = [a for a in self.activities if a.product == product]
            ts = [a.timestamp for a in rows]

            fig.add_trace(go.Scatter(
                x=ts, y=[a.mid for a in rows],
                name="mid", line=dict(color="#8892a8", width=1, dash="dot"),
                legendgroup=product, showlegend=(i == 1)
            ), row=1, col=i)

            fig.add_trace(go.Scatter(
                x=[a.timestamp for a in rows if a.bid1],
                y=[a.bid1 for a in rows if a.bid1],
                name="bid1", line=dict(color="#3b82f6", width=1),
                legendgroup=product, showlegend=(i == 1)
            ), row=1, col=i)

            fig.add_trace(go.Scatter(
                x=[a.timestamp for a in rows if a.ask1],
                y=[a.ask1 for a in rows if a.ask1],
                name="ask1", line=dict(color="#ef4444", width=1),
                legendgroup=product, showlegend=(i == 1)
            ), row=1, col=i)

            fig.add_trace(go.Scatter(
                x=[a.timestamp for a in rows if a.bid2],
                y=[a.bid2 for a in rows if a.bid2],
                name="bid wall", line=dict(color="#3b82f6", width=0.5, dash="dot"),
                legendgroup=product, showlegend=(i == 1), opacity=0.4
            ), row=1, col=i)

            fig.add_trace(go.Scatter(
                x=[a.timestamp for a in rows if a.ask2],
                y=[a.ask2 for a in rows if a.ask2],
                name="ask wall", line=dict(color="#ef4444", width=0.5, dash="dot"),
                legendgroup=product, showlegend=(i == 1), opacity=0.4
            ), row=1, col=i)

        layout = self._layout("Order book", 350)
        layout.pop("xaxis", None)
        layout.pop("yaxis", None)
        fig.update_layout(**layout)
        for i in range(1, n + 1):
            fig.update_xaxes(gridcolor=self.GRID, row=1, col=i)
            fig.update_yaxes(gridcolor=self.GRID, row=1, col=i)
        fig.show()

    def plot_spreads(self):
        """Spread distribution per product."""
        n = len(self.products)
        fig = make_subplots(rows=1, cols=n, subplot_titles=[f"{p} spread" for p in self.products],
                           horizontal_spacing=0.06)

        for i, product in enumerate(self.products, 1):
            rows = [a for a in self.activities if a.product == product]
            spreads = [a.spread for a in rows if a.spread is not None]
            c = self._color(product, i - 1)

            if spreads:
                fig.add_trace(go.Histogram(
                    x=spreads, name=product, marker_color=c, opacity=0.7,
                    showlegend=False
                ), row=1, col=i)

                avg_s = sum(spreads) / len(spreads)
                fig.add_vline(x=avg_s, line_dash="dash", line_color="#f59e0b",
                             annotation_text=f"avg={avg_s:.1f}",
                             annotation_font_color="#f59e0b", row=1, col=i)

        layout = self._layout("Spread distribution", 300)
        layout.pop("xaxis", None)
        layout.pop("yaxis", None)
        fig.update_layout(**layout)
        fig.show()

    def plot_product(self, product: str):
        """3-panel deep dive: price+book, PnL, spread."""
        if not HAS_PLOTLY:
            raise ImportError("plotly required")

        rows = [a for a in self.activities if a.product == product]
        if not rows:
            print(f"No data for {product}")
            return

        ts = [a.timestamp for a in rows]
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=[f"{product} — order book", f"{product} — PnL", f"{product} — spread"],
            row_heights=[0.45, 0.3, 0.25],
            vertical_spacing=0.08
        )

        # Panel 1: Order book
        fig.add_trace(go.Scatter(x=ts, y=[a.mid for a in rows],
            name="mid", line=dict(color="#8892a8", width=1, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=ts, y=[a.wall_mid for a in rows],
            name="wall_mid", line=dict(color="#f59e0b", width=1.5)), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=[a.timestamp for a in rows if a.bid1], y=[a.bid1 for a in rows if a.bid1],
            name="bid1", line=dict(color="#3b82f6", width=0.8)), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=[a.timestamp for a in rows if a.ask1], y=[a.ask1 for a in rows if a.ask1],
            name="ask1", line=dict(color="#ef4444", width=0.8)), row=1, col=1)

        # Panel 2: PnL
        pnls = [a.pnl for a in rows]
        fig.add_trace(go.Scatter(x=ts, y=pnls, name="PnL",
            fill="tozeroy", line=dict(color="#6366f1", width=1.5),
            fillcolor="rgba(99,102,241,0.1)"), row=2, col=1)

        # Panel 3: Spread
        spreads = [a.spread if a.spread else 0 for a in rows]
        fig.add_trace(go.Scatter(x=ts, y=spreads, name="spread",
            line=dict(color="#22c55e", width=0.8)), row=3, col=1)

        layout = self._layout(f"{product} — detailed view", 700)
        layout.pop("xaxis", None)
        layout.pop("yaxis", None)
        fig.update_layout(**layout)
        for r in range(1, 4):
            fig.update_xaxes(gridcolor=self.GRID, row=r, col=1)
            fig.update_yaxes(gridcolor=self.GRID, row=r, col=1)
        fig.update_xaxes(title_text="Timestamp", row=3, col=1)
        fig.show()


# =====================================================================
#  CLI
# =====================================================================

def main():
    if len(sys.argv) < 2:
        print("Usage: python prosperity_log.py <logfile> [--summary] [--product X] [--export out.csv]")
        sys.exit(1)

    filepath = sys.argv[1]
    log = ProsperityLog.from_file(filepath)

    do_summary = "--summary" in sys.argv or len(sys.argv) == 2
    product_filter = None
    export_path = None

    for i, arg in enumerate(sys.argv[2:], 2):
        if arg == "--product" and i + 1 < len(sys.argv):
            product_filter = sys.argv[i + 1]
        if arg == "--export" and i + 1 < len(sys.argv):
            export_path = sys.argv[i + 1]

    if do_summary:
        log.summary()
    if product_filter:
        log.product_summary(product_filter)
    if export_path:
        log.export_csv(export_path)


if __name__ == "__main__":
    main()