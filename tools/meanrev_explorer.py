"""
IMC Prosperity 4 — Round 0 Explorer (compact)
Usage: python3 explore.py <file.json> <file.log>
"""

import json, sys, math
import numpy as np
from collections import defaultdict, Counter
from dataclasses import dataclass
from typing import Dict, List, Optional

# ── Data structures ──

@dataclass
class Snap:
    ts: int; sym: str; bids: Dict[int,int]; asks: Dict[int,int]; mid: float; pnl: float
    @property
    def best_bid(self): return max(self.bids) if self.bids else None
    @property
    def best_ask(self): return min(self.asks) if self.asks else None
    @property
    def spread(self):
        b, a = self.best_bid, self.best_ask
        return a - b if b is not None and a is not None else None
    @property
    def bid_wall(self): return min(self.bids) if self.bids else None
    @property
    def ask_wall(self): return max(self.asks) if self.asks else None
    @property
    def wall_mid(self):
        b, a = self.bid_wall, self.ask_wall
        return (b + a) / 2 if b is not None and a is not None else None
    @property
    def weighted_mid(self):
        b, a = self.best_bid, self.best_ask
        if b is None or a is None: return None
        bv, av = self.bids[b], self.asks[a]
        return (b * av + a * bv) / (bv + av) if bv + av > 0 else self.mid
    @property
    def imbalance(self):
        tb = sum(self.bids.values()); ta = sum(self.asks.values())
        return (tb - ta) / (tb + ta) if tb + ta > 0 else 0.0

# ── Parsers ──

def parse_book(log_str):
    snaps = defaultdict(list)
    for line in log_str.strip().split('\n')[1:]:
        p = line.split(';')
        if len(p) < 17: continue
        sym, ts = p[2], int(p[1])
        bids, asks = {}, {}
        for i in range(3):
            pi, vi = 3+i*2, 4+i*2
            if p[pi] and p[vi]:
                v = int(p[vi])
                if v > 0: bids[int(p[pi])] = v
                else: asks[int(p[pi])] = abs(v)
        for i in range(3):
            pi, vi = 9+i*2, 10+i*2
            if p[pi] and p[vi]: asks[int(p[pi])] = abs(int(p[vi]))
        snaps[sym].append(Snap(ts, sym, bids, asks, float(p[15]) if p[15] else 0, float(p[16]) if p[16] else 0))
    for s in snaps: snaps[s].sort(key=lambda x: x.ts)
    return dict(snaps)

def load(json_path, log_path):
    with open(json_path) as f: j = json.load(f)
    with open(log_path) as f: l = json.load(f)
    snaps = parse_book(j['activitiesLog'])
    trades = defaultdict(list)
    for t in l.get('tradeHistory', []):
        trades[t['symbol']].append(t)
    pnl = []
    for line in j.get('graphLog', '').strip().split('\n')[1:]:
        parts = line.split(';')
        if len(parts) == 2: pnl.append((int(parts[0]), float(parts[1])))
    return snaps, dict(trades), pnl, j.get('profit', 0), {p['symbol']: p['quantity'] for p in j.get('positions', [])}

# ── Analysis functions ──

def analyze_symbol(snaps, trades, sym):
    mids = np.array([s.mid for s in snaps])
    n = len(mids)
    mean_p, std_p = np.mean(mids), np.std(mids)
    cv = std_p / mean_p * 100

    # Returns & autocorrelation
    rets = np.diff(mids)
    ac1 = np.corrcoef(rets[:-1], rets[1:])[0, 1] if len(rets) > 2 else 0

    # OU fit: ΔX = a + b*X → θ=-b, μ=a/θ
    dx, x = np.diff(mids), mids[:-1]
    A = np.column_stack([np.ones(len(x)), x])
    coef = np.linalg.lstsq(A, dx, rcond=None)[0]
    theta = -coef[1]
    mu = coef[0] / theta if theta > 0 else mean_p
    sigma = np.std(dx - (coef[0] + coef[1] * x))
    half_life = np.log(2) / theta if theta > 0 else float('inf')
    ss_std = sigma / np.sqrt(2 * theta) if theta > 0 else float('inf')

    # Spread
    spreads = np.array([s.spread for s in snaps if s.spread is not None])
    spread_mode = int(Counter(spreads.astype(int)).most_common(1)[0][0]) if len(spreads) > 0 else 0

    # Wall stability
    wm = np.array([s.wall_mid for s in snaps if s.wall_mid is not None])
    wall_std = np.std(wm) if len(wm) > 0 else 999

    # Fair value shootout (compact — just the ranking)
    window = 20
    estimators = {}
    if n > window + 10:
        # Wall Mid
        wm_arr = np.array([s.wall_mid if s.wall_mid else s.mid for s in snaps])
        estimators['wall_mid'] = np.mean([(mids[i+1] - wm_arr[i])**2 for i in range(window, n-1)])
        # EMA
        alpha = 2 / (window + 1); ema = mids[0]; errs = []
        for i in range(1, n-1):
            ema = alpha * mids[i] + (1 - alpha) * ema
            if i >= window: errs.append((mids[i+1] - ema)**2)
        estimators['ema'] = np.mean(errs)
        # Previous mid
        estimators['prev_mid'] = np.mean([(mids[i+1] - mids[i])**2 for i in range(window, n-1)])
        # LR
        errs = []
        for i in range(window, n-1):
            c = np.polyfit(np.arange(window), mids[i-window:i], 1)
            errs.append((mids[i+1] - (c[0]*window + c[1]))**2)
        estimators['lin_reg'] = np.mean(errs)

    best_est = min(estimators, key=estimators.get) if estimators else 'unknown'

    # Imbalance signal
    imb = np.array([snaps[i].imbalance for i in range(n-1)])
    fret = np.diff(mids)
    imb_corr = np.corrcoef(imb, fret)[0, 1] if len(imb) > 10 else 0

    # Spikes
    ret_std = np.std(rets)
    thr = 2 * ret_std
    up_spikes, dn_spikes = 0, 0
    for i in range(1, n - 5):
        move = mids[i] - mids[i-1]
        if abs(move) <= thr: continue
        for j in range(1, 6):
            if i+j < n and abs(mids[i+j] - mids[i]) > abs(move) * 0.5:
                if np.sign(mids[i+j] - mids[i]) != np.sign(move):
                    if move > 0: up_spikes += 1
                    else: dn_spikes += 1
                    break

    # Trade execution
    buy_edge, sell_edge = [], []
    mid_by_ts = {s.ts: s.mid for s in snaps}
    for t in trades:
        m = mid_by_ts.get(t['timestamp'])
        if not m: continue
        if t['buyer'] == 'SUBMISSION': buy_edge.append(m - t['price'])
        elif t['seller'] == 'SUBMISSION': sell_edge.append(t['price'] - m)

    # ── Print compact report ──
    is_pegged = cv < 0.05
    tag = "PEGGED" if is_pegged else "DRIFTING"

    print(f"\n{'━' * 60}")
    print(f"  {sym}  [{tag}]")
    print(f"{'━' * 60}")

    print(f"\n  Price structure")
    print(f"    mean={mean_p:.2f}  std={std_p:.2f}  CV={cv:.4f}%")
    print(f"    range=[{np.min(mids):.0f}, {np.max(mids):.0f}]  max_dev={np.max(np.abs(mids-mean_p)):.1f}")

    print(f"\n  OU parameters")
    print(f"    θ={theta:.4f}  μ={mu:.2f}  σ={sigma:.4f}")
    hl_str = f"{half_life:.1f}" if half_life < 9999 else "∞"
    ss_str = f"{ss_std:.2f}" if ss_std < 9999 else "∞"
    print(f"    half-life={hl_str} ticks  steady_std={ss_str}  95%=[{mu-1.96*ss_std:.0f}, {mu+1.96*ss_std:.0f}]")

    print(f"\n  Microstructure")
    print(f"    spread: mode={spread_mode}  mean={np.mean(spreads):.1f}")
    print(f"    walls: std={wall_std:.2f}  {'STABLE → use wall_mid' if wall_std < 2 else 'DRIFTING → walls follow price'}")
    print(f"    return autocorr(1)={ac1:.3f}  {'mean-reverting' if ac1 < -0.05 else 'trending' if ac1 > 0.05 else 'neutral'}")
    print(f"    imbalance→return corr={imb_corr:.3f}  {'USE as signal' if abs(imb_corr) > 0.03 else 'skip'}")

    print(f"\n  Fair value shootout (window={window})")
    if estimators:
        ranked = sorted(estimators.items(), key=lambda x: x[1])
        best_mse = ranked[0][1]
        for name, mse in ranked:
            pct = (mse/best_mse - 1) * 100
            star = " ★" if name == best_est else ""
            print(f"    {name:<12} MSE={mse:.4f}  ({pct:+.0f}%){star}")

    print(f"\n  Spikes (threshold=±{thr:.1f})")
    total_sp = up_spikes + dn_spikes
    print(f"    up={up_spikes}  down={dn_spikes}  total={total_sp}  per_1k_ticks={total_sp/(n/1000):.0f}")

    if trades:
        print(f"\n  Your execution ({len(trades)} fills)")
        if buy_edge:
            print(f"    buys:  avg_edge={np.mean(buy_edge):+.2f}  {'✓' if np.mean(buy_edge) > 0 else '✗'}  n={len(buy_edge)}")
        if sell_edge:
            print(f"    sells: avg_edge={np.mean(sell_edge):+.2f}  {'✓' if np.mean(sell_edge) > 0 else '✗'}  n={len(sell_edge)}")

    # ── Actionable parameters ──
    print(f"\n  ┌─ TRADER PARAMETERS ─────────────────────────────┐")
    if is_pegged:
        print(f"  │  fair_value    = {mu:.0f}  (hardcode)                │")
        print(f"  │  take_edge     = 1     (anything inside spread)  │")
        print(f"  │  make_offset   = 2     (bid {mu:.0f}-2, ask {mu:.0f}+2)   │")
    else:
        print(f"  │  fair_method   = {best_est:<12}                  │")
        print(f"  │  take_edge     = {max(2, int(thr)):<6}                          │")
        print(f"  │  make_offset   = 2                               │")
        print(f"  │  position_skew = 0.15   (tune via backtest)      │")
        print(f"  │  half_life     = {hl_str:>5} ticks                     │")
    print(f"  └─────────────────────────────────────────────────┘")


def main():
    json_path = sys.argv[1] if len(sys.argv) > 1 else '/mnt/user-data/uploads/45482.json'
    log_path = sys.argv[2] if len(sys.argv) > 2 else '/mnt/user-data/uploads/45482.log'

    snaps, trades, pnl, profit, positions = load(json_path, log_path)

    print(f"  Round 0 | profit={profit:.0f} | positions={positions}")

    for sym in snaps:
        analyze_symbol(snaps[sym], trades.get(sym, []), sym)

    # PnL summary
    if pnl:
        vals = [p[1] for p in pnl]
        print(f"\n{'━' * 60}")
        print(f"  PnL curve")
        print(f"{'━' * 60}")
        print(f"    final={profit:.0f}  max={max(vals):.0f}  min={min(vals):.0f}  drawdown={max(vals)-min(vals):.0f}")
        q = len(vals) // 4
        if q > 0:
            for i in range(4):
                s, e = vals[i*q], vals[min((i+1)*q-1, len(vals)-1)]
                print(f"    Q{i+1}: {s:.0f} → {e:.0f}  (Δ={e-s:+.0f})")

if __name__ == "__main__":
    main()