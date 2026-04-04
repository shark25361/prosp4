"""
Black-Scholes-Merton Lookup Table Generator — IMC Prosperity 4

Precomputes option prices, greeks, and implied volatility for a grid of
(spot, strike, time_to_expiry, volatility) combinations. Exports as a
Python dict you paste into trader.py for zero-cost runtime lookups.

Also includes volatility smile fitting and plotting.

CMD:
    python tools/bsm_lut.py                          # generate LUT
    python tools/bsm_lut.py scripts/bsm_table.py     # custom output path

Jupyter:
    from tools.bsm_lut import BSMEngine, VolSmile
    
    engine = BSMEngine()
    engine.greeks(S=10000, K=10000, T=7/365, sigma=0.25)
    
    smile = VolSmile()
    smile.add(strike=9500, market_price=520, S=10000, T=7/365)
    smile.add(strike=9750, market_price=310, S=10000, T=7/365)
    smile.add(strike=10000, market_price=150, S=10000, T=7/365)
    smile.add(strike=10250, market_price=55, S=10000, T=7/365)
    smile.add(strike=10500, market_price=12, S=10000, T=7/365)
    smile.fit()
    smile.plot()
    smile.plot_surface(S=10000, days_range=[1,2,3,5,7])
"""

import math
import json
import sys
from pathlib import Path
from typing import Dict, Tuple, List, Optional

try:
    import numpy as np
    HAS_NP = True
except ImportError:
    HAS_NP = False

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


# =====================================================================
#  CONFIGURATION
# =====================================================================

SPOT_MIN = 9500
SPOT_MAX = 10500
SPOT_STEP = 25

STRIKES = [9500, 9750, 10000, 10250, 10500]

EXPIRY_DAYS = [1, 2, 3, 4, 5, 6, 7]

VOL_MIN = 0.05
VOL_MAX = 0.80
VOL_STEP = 0.01

RISK_FREE = 0.0
DAYS_PER_YEAR = 365


# =====================================================================
#  BSM Engine
# =====================================================================

class BSMEngine:
    """Pure-Python Black-Scholes engine. No scipy needed."""

    def __init__(self, r: float = RISK_FREE):
        self.r = r

    @staticmethod
    def norm_cdf(x: float) -> float:
        """CDF of standard normal. Abramowitz & Stegun approximation."""
        a1, a2, a3, a4, a5 = 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429
        p = 0.3275911
        sign = 1 if x >= 0 else -1
        x = abs(x) / math.sqrt(2)
        t = 1.0 / (1.0 + p * x)
        y = 1.0 - (((((a5*t + a4)*t) + a3)*t + a2)*t + a1) * t * math.exp(-x*x)
        return 0.5 * (1.0 + sign * y)

    @staticmethod
    def norm_pdf(x: float) -> float:
        return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)

    def d1d2(self, S, K, T, sigma):
        if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
            return 0.0, 0.0
        sqrt_T = math.sqrt(T)
        d1 = (math.log(S/K) + (self.r + 0.5*sigma*sigma)*T) / (sigma*sqrt_T)
        return d1, d1 - sigma*sqrt_T

    def call_price(self, S, K, T, sigma):
        if T <= 0: return max(0, S - K)
        d1, d2 = self.d1d2(S, K, T, sigma)
        return S * self.norm_cdf(d1) - K * math.exp(-self.r*T) * self.norm_cdf(d2)

    def put_price(self, S, K, T, sigma):
        if T <= 0: return max(0, K - S)
        d1, d2 = self.d1d2(S, K, T, sigma)
        return K * math.exp(-self.r*T) * self.norm_cdf(-d2) - S * self.norm_cdf(-d1)

    def greeks(self, S, K, T, sigma) -> Dict[str, float]:
        if T <= 0 or sigma <= 0:
            return {"cp": max(0,S-K), "pp": max(0,K-S), "cd": 1.0 if S>K else 0.0,
                    "pd": -1.0 if S<K else 0.0, "g": 0.0, "v": 0.0, "ct": 0.0, "pt": 0.0}

        d1, d2 = self.d1d2(S, K, T, sigma)
        sqrt_T = math.sqrt(T)
        exp_rT = math.exp(-self.r * T)
        nd1, nd2, pd1 = self.norm_cdf(d1), self.norm_cdf(d2), self.norm_pdf(d1)

        return {
            "cp": round(S*nd1 - K*exp_rT*nd2, 4),
            "pp": round(K*exp_rT*self.norm_cdf(-d2) - S*self.norm_cdf(-d1), 4),
            "cd": round(nd1, 4), "pd": round(nd1 - 1, 4),
            "g": round(pd1 / (S*sigma*sqrt_T), 6),
            "v": round(S*pd1*sqrt_T, 4),
            "ct": round((-(S*pd1*sigma)/(2*sqrt_T) - self.r*K*exp_rT*nd2)/DAYS_PER_YEAR, 4),
            "pt": round((-(S*pd1*sigma)/(2*sqrt_T) + self.r*K*exp_rT*self.norm_cdf(-d2))/DAYS_PER_YEAR, 4),
        }

    def implied_vol(self, market_price, S, K, T, is_call=True, tol=1e-6, max_iter=50) -> float:
        """Newton-Raphson IV solver."""
        if T <= 0 or market_price <= 0:
            return 0.0
        sigma = 0.3
        for _ in range(max_iter):
            g = self.greeks(S, K, T, sigma)
            price = g["cp"] if is_call else g["pp"]
            vega = g["v"]
            if vega < 1e-10: break
            diff = price - market_price
            if abs(diff) < tol: return round(sigma, 6)
            sigma -= diff / vega
            sigma = max(0.001, min(3.0, sigma))
        return round(sigma, 6)


# =====================================================================
#  Volatility Smile
# =====================================================================

class VolSmile:
    """
    Collects observed option prices, computes implied vols, fits a 
    parabola to the smile, and provides plotting + fair value computation.
    
    The volatility smile is the curve of IV vs moneyness (or strike).
    In a perfect BSM world this would be flat. In reality it's curved —
    typically a parabola (smile) or skew.
    
    Frankfurt Hedgehogs' approach:
    1. Compute IV for each strike from market prices
    2. Fit a parabola: IV = a*m² + b*m + c  where m = ln(K/S) (log-moneyness)
    3. Theoretical price = BSM(S, K, T, fitted_IV)
    4. If market_price != theoretical → mispricing → trade it
    """

    def __init__(self):
        self.engine = BSMEngine()
        self.observations: List[dict] = []
        self.coeffs: Optional[tuple] = None  # (a, b, c) parabola fit

    def add(self, strike: float, market_price: float, S: float, T: float, is_call: bool = True):
        """Add an observed option price."""
        iv = self.engine.implied_vol(market_price, S, strike, T, is_call)
        moneyness = math.log(strike / S) if S > 0 else 0

        self.observations.append({
            "K": strike, "S": S, "T": T, "market_price": market_price,
            "iv": iv, "moneyness": moneyness, "is_call": is_call,
        })

    def fit(self):
        """Fit a parabola to IV vs moneyness: IV = a*m² + b*m + c"""
        if not HAS_NP:
            raise ImportError("numpy required for fitting")
        if len(self.observations) < 3:
            print("  Need at least 3 observations to fit a parabola")
            return

        m = np.array([o["moneyness"] for o in self.observations])
        iv = np.array([o["iv"] for o in self.observations])

        # Filter out zero/invalid IVs
        mask = iv > 0.001
        m, iv = m[mask], iv[mask]

        if len(m) < 3:
            print("  Not enough valid IVs to fit")
            return

        # Fit degree-2 polynomial: IV = a*m² + b*m + c
        self.coeffs = tuple(np.polyfit(m, iv, 2))
        a, b, c = self.coeffs
        print(f"  Smile fit: IV = {a:.4f}*m² + {b:.4f}*m + {c:.4f}")
        print(f"  ATM vol (m=0): {c:.4f} = {c*100:.1f}%")

        # Show residuals
        fitted = np.polyval(self.coeffs, m)
        residuals = iv - fitted
        print(f"  Max residual: {max(abs(residuals)):.4f} ({max(abs(residuals))*100:.2f}%)")

    def predict_iv(self, strike: float, S: float) -> float:
        """Predict IV from fitted smile for any strike."""
        if self.coeffs is None:
            raise ValueError("Call fit() first")
        m = math.log(strike / S) if S > 0 else 0
        return self.coeffs[0] * m**2 + self.coeffs[1] * m + self.coeffs[2]

    def fair_price(self, strike: float, S: float, T: float, is_call: bool = True) -> float:
        """Theoretical price from fitted smile."""
        iv = self.predict_iv(strike, S)
        if is_call:
            return self.engine.call_price(S, strike, T, iv)
        return self.engine.put_price(S, strike, T, iv)

    def mispricings(self) -> List[dict]:
        """Compare market prices vs smile-fitted theoretical prices."""
        if self.coeffs is None:
            raise ValueError("Call fit() first")

        results = []
        for o in self.observations:
            fitted_iv = self.predict_iv(o["K"], o["S"])
            theo = self.engine.call_price(o["S"], o["K"], o["T"], fitted_iv) if o["is_call"] \
                else self.engine.put_price(o["S"], o["K"], o["T"], fitted_iv)
            diff = o["market_price"] - theo

            results.append({
                "strike": o["K"], "market": o["market_price"], "theo": round(theo, 2),
                "diff": round(diff, 2), "market_iv": o["iv"], "fitted_iv": round(fitted_iv, 4),
                "iv_diff": round(o["iv"] - fitted_iv, 4),
                "signal": "BUY" if diff < -1 else ("SELL" if diff > 1 else "HOLD"),
            })
        return results

    # ── Plotting ──────────────────────────────────────────────

    def plot(self):
        """Plot the volatility smile with observed points and fitted curve."""
        if not HAS_PLOTLY:
            raise ImportError("plotly required")

        obs_m = [o["moneyness"] for o in self.observations]
        obs_iv = [o["iv"] * 100 for o in self.observations]
        obs_k = [o["K"] for o in self.observations]

        fig = make_subplots(rows=2, cols=2,
            subplot_titles=["IV vs moneyness", "IV vs strike", "Price deviations", "Mispricing signals"],
            vertical_spacing=0.12, horizontal_spacing=0.08)

        dark = dict(template="plotly_dark", paper_bgcolor="#0a0e17", plot_bgcolor="#111827",
                    font=dict(color="#e2e8f0", size=12), height=600,
                    margin=dict(l=50, r=30, t=40, b=40))

        # ── Panel 1: IV vs moneyness ──────────────────────────
        fig.add_trace(go.Scatter(
            x=obs_m, y=obs_iv, mode="markers",
            marker=dict(color="#18ffff", size=10, line=dict(width=1, color="#0a0e17")),
            name="observed", text=[f"K={k}" for k in obs_k], hoverinfo="text+y"
        ), row=1, col=1)

        if self.coeffs is not None:
            m_range = np.linspace(min(obs_m) - 0.02, max(obs_m) + 0.02, 100)
            fitted_iv = np.polyval(self.coeffs, m_range) * 100
            fig.add_trace(go.Scatter(
                x=m_range.tolist(), y=fitted_iv.tolist(), mode="lines",
                line=dict(color="#ffd740", width=2), name="fitted parabola"
            ), row=1, col=1)

        fig.update_xaxes(title_text="log-moneyness ln(K/S)", row=1, col=1, gridcolor="rgba(255,255,255,.04)")
        fig.update_yaxes(title_text="IV (%)", row=1, col=1, gridcolor="rgba(255,255,255,.04)")

        # ── Panel 2: IV vs strike ─────────────────────────────
        fig.add_trace(go.Scatter(
            x=obs_k, y=obs_iv, mode="markers+lines",
            marker=dict(color="#18ffff", size=8), line=dict(color="#18ffff", width=1),
            name="observed IV", showlegend=False
        ), row=1, col=2)

        if self.coeffs is not None:
            S = self.observations[0]["S"]
            k_range = np.linspace(min(obs_k) - 100, max(obs_k) + 100, 100)
            m_range = np.log(k_range / S)
            fitted_iv = np.polyval(self.coeffs, m_range) * 100
            fig.add_trace(go.Scatter(
                x=k_range.tolist(), y=fitted_iv.tolist(), mode="lines",
                line=dict(color="#ffd740", width=2, dash="dash"), name="fitted", showlegend=False
            ), row=1, col=2)

        fig.update_xaxes(title_text="Strike", row=1, col=2, gridcolor="rgba(255,255,255,.04)")
        fig.update_yaxes(title_text="IV (%)", row=1, col=2, gridcolor="rgba(255,255,255,.04)")

        # ── Panel 3: Price deviations over strikes ────────────
        if self.coeffs is not None:
            mp = self.mispricings()
            strikes = [m["strike"] for m in mp]
            diffs = [m["diff"] for m in mp]
            colors = ["#00e676" if d < 0 else "#ff5252" for d in diffs]

            fig.add_trace(go.Bar(
                x=strikes, y=diffs, marker_color=colors,
                name="market - theo", showlegend=False
            ), row=2, col=1)
            fig.add_hline(y=0, line_dash="dot", line_color="#556b8a", row=2, col=1)

        fig.update_xaxes(title_text="Strike", row=2, col=1, gridcolor="rgba(255,255,255,.04)")
        fig.update_yaxes(title_text="Price diff (XIRECs)", row=2, col=1, gridcolor="rgba(255,255,255,.04)")

        # ── Panel 4: Mispricing signals ───────────────────────
        if self.coeffs is not None:
            mp = self.mispricings()
            sig_colors = {"BUY": "#00e676", "SELL": "#ff5252", "HOLD": "#556b8a"}
            fig.add_trace(go.Scatter(
                x=[m["strike"] for m in mp],
                y=[m["iv_diff"] * 100 for m in mp],
                mode="markers+text",
                marker=dict(size=14, color=[sig_colors[m["signal"]] for m in mp],
                           line=dict(width=1, color="#0a0e17")),
                text=[m["signal"] for m in mp],
                textposition="top center", textfont=dict(size=10, color="#e2e8f0"),
                name="signals", showlegend=False
            ), row=2, col=2)
            fig.add_hline(y=0, line_dash="dot", line_color="#556b8a", row=2, col=2)

        fig.update_xaxes(title_text="Strike", row=2, col=2, gridcolor="rgba(255,255,255,.04)")
        fig.update_yaxes(title_text="IV deviation (%)", row=2, col=2, gridcolor="rgba(255,255,255,.04)")

        fig.update_layout(**dark)
        fig.show()

    def plot_surface(self, S: float, days_range: List[int] = None):
        """3D volatility surface: IV vs (strike, time to expiry)."""
        if not HAS_PLOTLY or not HAS_NP:
            raise ImportError("plotly and numpy required")
        if self.coeffs is None:
            raise ValueError("Call fit() first")

        if days_range is None:
            days_range = [1, 2, 3, 5, 7]

        k_range = np.linspace(STRIKES[0], STRIKES[-1], 50)
        t_range = np.array(days_range)

        K_grid, T_grid = np.meshgrid(k_range, t_range)
        IV_grid = np.zeros_like(K_grid)

        for i in range(K_grid.shape[0]):
            for j in range(K_grid.shape[1]):
                m = math.log(K_grid[i, j] / S)
                IV_grid[i, j] = (self.coeffs[0] * m**2 + self.coeffs[1] * m + self.coeffs[2]) * 100

        fig = go.Figure(data=[go.Surface(
            x=k_range, y=t_range, z=IV_grid,
            colorscale=[[0, "#0a0e17"], [0.3, "#448aff"], [0.6, "#18ffff"], [0.8, "#ffd740"], [1, "#ff5252"]],
            contours_z=dict(show=True, usecolormap=True, project_z=True),
        )])

        fig.update_layout(
            template="plotly_dark", paper_bgcolor="#0a0e17",
            font=dict(color="#e2e8f0", size=12), height=550,
            scene=dict(
                xaxis=dict(title="Strike", backgroundcolor="#111827", gridcolor="rgba(255,255,255,.06)"),
                yaxis=dict(title="Days to expiry", backgroundcolor="#111827", gridcolor="rgba(255,255,255,.06)"),
                zaxis=dict(title="IV (%)", backgroundcolor="#111827", gridcolor="rgba(255,255,255,.06)"),
            ),
            margin=dict(l=0, r=0, t=30, b=0),
        )
        fig.show()

    def plot_term_structure(self, S: float, days_range: List[int] = None):
        """IV term structure: how ATM vol changes with time to expiry."""
        if not HAS_PLOTLY:
            raise ImportError("plotly required")
        if self.coeffs is None:
            raise ValueError("Call fit() first")

        if days_range is None:
            days_range = list(range(1, 8))

        # ATM = moneyness 0, so IV = c (the constant term)
        atm_iv = self.coeffs[2] * 100

        # For each strike, show how IV changes across maturities
        # (In this simple model, smile shape doesn't change with T,
        #  but in a real market it does — this is a starting framework)
        fig = go.Figure()
        for K in STRIKES:
            m = math.log(K / S)
            iv = (self.coeffs[0]*m**2 + self.coeffs[1]*m + self.coeffs[2]) * 100
            fig.add_trace(go.Scatter(
                x=days_range, y=[iv]*len(days_range),
                mode="lines+markers", name=f"K={K}",
                line=dict(width=2), marker=dict(size=6)
            ))

        fig.update_layout(
            template="plotly_dark", paper_bgcolor="#0a0e17", plot_bgcolor="#111827",
            font=dict(color="#e2e8f0", size=12), height=350,
            xaxis=dict(title="Days to expiry", gridcolor="rgba(255,255,255,.04)"),
            yaxis=dict(title="IV (%)", gridcolor="rgba(255,255,255,.04)"),
            margin=dict(l=50, r=30, t=30, b=40),
        )
        fig.show()


# =====================================================================
#  LUT Generator
# =====================================================================

def generate_lut() -> dict:
    engine = BSMEngine()
    lut = {}
    spots = list(range(SPOT_MIN, SPOT_MAX + 1, SPOT_STEP))
    vols = [round(VOL_MIN + i*VOL_STEP, 2) for i in range(int((VOL_MAX-VOL_MIN)/VOL_STEP)+1)]
    total = len(spots) * len(STRIKES) * len(EXPIRY_DAYS) * len(vols)
    count = 0

    for S in spots:
        lut[S] = {}
        for K in STRIKES:
            lut[S][K] = {}
            for days in EXPIRY_DAYS:
                T = days / DAYS_PER_YEAR
                lut[S][K][days] = {}
                for sigma in vols:
                    vol_key = int(sigma * 100)
                    g = engine.greeks(S, K, T, sigma)
                    lut[S][K][days][vol_key] = {
                        "cp": round(g["cp"], 2), "pp": round(g["pp"], 2),
                        "cd": round(g["cd"], 3), "pd": round(g["pd"], 3),
                        "g": round(g["g"], 5), "v": round(g["v"], 2),
                        "ct": round(g["ct"], 3), "pt": round(g["pt"], 3),
                    }
                    count += 1
                    if count % 10000 == 0:
                        print(f"  {count:,}/{total:,} ({100*count/total:.0f}%)")
    return lut


def generate_iv_lut() -> dict:
    engine = BSMEngine()
    iv_lut = {}
    spots = list(range(SPOT_MIN, SPOT_MAX + 1, SPOT_STEP))
    total = len(spots) * len(STRIKES) * len(EXPIRY_DAYS)
    count = 0

    for S in spots:
        iv_lut[S] = {}
        for K in STRIKES:
            iv_lut[S][K] = {}
            for days in EXPIRY_DAYS:
                T = days / DAYS_PER_YEAR
                price_to_vol = {}
                for vol_pct in range(int(VOL_MIN*100), int(VOL_MAX*100)+1):
                    sigma = vol_pct / 100
                    cp = round(engine.call_price(S, K, T, sigma), 1)
                    if cp not in price_to_vol:
                        price_to_vol[cp] = vol_pct
                iv_lut[S][K][days] = price_to_vol
                count += 1
                if count % 100 == 0:
                    print(f"  IV table: {count:,}/{total:,}")
    return iv_lut


# =====================================================================
#  Runtime lookup functions (paste into trader.py)
# =====================================================================

RUNTIME_CODE = '''
def bsm_lookup(lut, S, K, days, vol_pct):
    step = {step}
    S_key = round(S / step) * step
    try:
        return lut[S_key][K][days][vol_pct]
    except KeyError:
        return None

def iv_lookup(iv_lut, S, K, days, market_price):
    step = {step}
    S_key = round(S / step) * step
    price_key = round(market_price, 1)
    try:
        table = iv_lut[S_key][K][days]
        if price_key in table:
            return table[price_key]
        closest = min(table.keys(), key=lambda p: abs(p - price_key))
        if abs(closest - price_key) < 5:
            return table[closest]
        return None
    except KeyError:
        return None
'''


def export(lut, iv_lut, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f'"""BSM LUT — spot {SPOT_MIN}-{SPOT_MAX}, strikes {STRIKES}, vol {VOL_MIN:.0%}-{VOL_MAX:.0%}"""\n\n')
        f.write(f"BSM_LUT = {json.dumps(lut, separators=(',',':'))}\n\n")
        f.write(f"IV_LUT = {json.dumps(iv_lut, separators=(',',':'))}\n\n")
        f.write(RUNTIME_CODE.replace("{step}", str(SPOT_STEP)))

    size_mb = Path(output_path).stat().st_size / (1024*1024)
    print(f"\n  Exported to {output_path} ({size_mb:.1f} MB)")


def main():
    output = sys.argv[1] if len(sys.argv) > 1 else "scripts/bsm_table.py"

    print(f"\nBSM LUT Generator")
    print(f"  Spots: {SPOT_MIN}-{SPOT_MAX} (step {SPOT_STEP}), Strikes: {STRIKES}")
    print(f"  Vol: {VOL_MIN:.0%}-{VOL_MAX:.0%} (step {VOL_STEP:.0%}), Expiry: {EXPIRY_DAYS} days\n")

    print("Generating pricing + greeks table...")
    lut = generate_lut()

    print("\nGenerating IV reverse lookup...")
    iv_lut = generate_iv_lut()

    export(lut, iv_lut, output)

    engine = BSMEngine()
    print("\n  Sanity check:")
    g = engine.greeks(10000, 10000, 7/365, 0.25)
    print(f"    ATM call (S=10000, K=10000, T=7d, σ=25%): {g['cp']:.2f}")
    print(f"    Delta: {g['cd']:.3f}  Gamma: {g['g']:.6f}  Vega: {g['v']:.2f}")
    iv = engine.implied_vol(g["cp"], 10000, 10000, 7/365)
    print(f"    IV roundtrip: {iv:.4f} (should be ~0.2500)\n")


if __name__ == "__main__":
    main()