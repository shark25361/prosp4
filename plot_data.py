import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Load all CSVs
data = [
    ("Day -2", "p4_data/round0/prices_round_0_day_-2.csv", "p4_data/round0/trades_round_0_day_-2.csv"),
    ("Day -1", "p4_data/round0/prices_round_0_day_-1.csv", "p4_data/round0/trades_round_0_day_-1.csv"),
]

prices_all = []
trades_all = []
for day_label, pf, tf in data:
    p = pd.read_csv(pf, sep=";")
    t = pd.read_csv(tf, sep=";")
    p["day_label"] = day_label
    t["day_label"] = day_label
    prices_all.append(p)
    trades_all.append(t)

prices = pd.concat(prices_all)
trades = pd.concat(trades_all)

# Total bid/ask wall = sum of all bid/ask volumes
prices["bid_wall"] = prices[["bid_volume_1", "bid_volume_2", "bid_volume_3"]].sum(axis=1)
prices["ask_wall"] = prices[["ask_volume_1", "ask_volume_2", "ask_volume_3"]].sum(axis=1)

products = prices["product"].unique()
days = prices["day_label"].unique()

for product in products:
    fig = make_subplots(
        rows=2, cols=len(days),
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=[f"{product} — {d}" for d in days] + [f"Order Book Wall — {d}" for d in days],
        row_heights=[0.65, 0.35],
    )

    for j, day in enumerate(days, 1):
        p = prices[(prices["product"] == product) & (prices["day_label"] == day)]
        t = trades[(trades["symbol"] == product) & (trades["day_label"] == day)]

        # Mid price
        fig.add_trace(go.Scatter(x=p["timestamp"], y=p["mid_price"], name="Mid", line=dict(color="blue", width=1),
                                 showlegend=(j == 1)), row=1, col=j)
        # Best bid
        fig.add_trace(go.Scatter(x=p["timestamp"], y=p["bid_price_1"], name="Best Bid", line=dict(color="green", width=0.8, dash="dot"),
                                 showlegend=(j == 1)), row=1, col=j)
        # Best ask
        fig.add_trace(go.Scatter(x=p["timestamp"], y=p["ask_price_1"], name="Best Ask", line=dict(color="red", width=0.8, dash="dot"),
                                 showlegend=(j == 1)), row=1, col=j)
        # Trades
        fig.add_trace(go.Scatter(x=t["timestamp"], y=t["price"], mode="markers", name="Trade",
                                 marker=dict(color="green", symbol="triangle-up", size=6),
                                 showlegend=(j == 1)), row=1, col=j)

        # Bid wall
        fig.add_trace(go.Bar(x=p["timestamp"], y=p["bid_wall"], name="Bid Wall", marker_color="rgba(0,180,0,0.4)",
                             showlegend=(j == 1)), row=2, col=j)
        # Ask wall
        fig.add_trace(go.Bar(x=p["timestamp"], y=p["ask_wall"], name="Ask Wall", marker_color="rgba(220,0,0,0.4)",
                             showlegend=(j == 1)), row=2, col=j)

    fig.update_layout(title=product, height=700, barmode="overlay", legend=dict(orientation="h", y=1.02))
    fig.update_xaxes(title_text="Timestamp", row=2)
    fig.show()