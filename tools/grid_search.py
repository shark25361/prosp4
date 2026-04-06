"""
Parameter Grid Search — IMC Prosperity 4

Creates modified copies of your strategy in scripts/grid_runs/,
runs each through the backtester in parallel, stores all output in grid_results.log.

Usage:
    python tools/grid_search.py scripts/trader.py 0 --data p4_data
    python tools/grid_search.py scripts/trader.py 0 --data p4_data -j 8   # limit workers
"""

import sys
import os
import re
import subprocess
import shutil
from pathlib import Path
from itertools import product as iterproduct
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed


# =====================================================================
#  Define your parameter grid here
# =====================================================================
PARAM_GRID = {
    "EMA_WINDOW": [20, 30, 40, 50, 75, 100],
    "SKEW_K": [1, 2, 3, 4, 5],
}

# Max parallel workers (default: CPU count)
DEFAULT_WORKERS = os.cpu_count() or 4


def modify_script(original: str, params: dict) -> str:
    """Replace parameter values in the script source code."""
    modified = original
    for name, value in params.items():
        pattern = rf"^(\s*{name}\s*=\s*)([^\s#]+)(.*?)$"
        replacement = rf"\g<1>{value}\g<3>"
        modified = re.sub(pattern, replacement, modified, flags=re.MULTILINE)
    return modified


def parse_pnl_from_output(output: str) -> dict:
    """Parse backtester stdout for PnL numbers."""
    pnl = {}
    for line in output.split("\n"):
        m = re.match(r"^\s*([A-Z_]+):\s*([\d,.\-]+)\s*$", line.strip())
        if m:
            pnl[m.group(1)] = float(m.group(2).replace(",", ""))

        m = re.match(r"^Total profit:\s*([\d,.\-]+)\s*$", line.strip())
        if m:
            pnl["TOTAL"] = float(m.group(1).replace(",", ""))

    return pnl


def run_single(args):
    """Run a single backtest. Designed to be called in a worker process."""
    idx, params, script_path, bt_args, project_dir = args

    try:
        proc = subprocess.run(
            [sys.executable, "-m", "prosperity3bt", str(script_path)] + bt_args + ["--merge-pnl", "--no-out"],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=str(project_dir),
        )
        pnl = parse_pnl_from_output(proc.stdout)
        total = pnl.get("TOTAL", 0)
        stderr = proc.stderr.strip()[:200] if proc.stderr.strip() else ""
        return idx, params, pnl, total, stderr, None
    except subprocess.TimeoutExpired:
        return idx, params, {}, 0, "", "TIMEOUT"
    except Exception as e:
        return idx, params, {}, 0, "", str(e)


def main():
    # Parse -j/--workers flag (remove from bt_args)
    raw_args = sys.argv[1:]
    workers = DEFAULT_WORKERS

    if len(raw_args) < 2:
        print("Usage: python grid_search.py <script.py> <round> [--data <path>] [-j <workers>]")
        sys.exit(1)

    script_file = raw_args[0]
    remaining = raw_args[1:]
    bt_args = []
    i = 0
    while i < len(remaining):
        if remaining[i] in ("-j", "--workers"):
            workers = int(remaining[i + 1])
            i += 2
        else:
            bt_args.append(remaining[i])
            i += 1

    script_path = Path(script_file).resolve()
    project_dir = script_path.parent.parent  # scripts/ -> project root
    original_source = script_path.read_text(encoding="utf-8")

    # Create grid_runs folder inside scripts/
    grid_dir = script_path.parent / "grid_runs"
    grid_dir.mkdir(exist_ok=True)

    # Results log file
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    results_log = project_dir / "backtests" / f"grid_{timestamp}.log"
    results_log.parent.mkdir(exist_ok=True)

    param_names = list(PARAM_GRID.keys())
    param_values = list(PARAM_GRID.values())
    combos = list(iterproduct(*param_values))

    print(f"\nGrid search: {len(combos)} combinations, {workers} workers")
    print(f"Parameters: {param_names}")
    print(f"Results log: {results_log}")
    print(f"{'='*70}")

    # ── Phase 1: Generate all script files ────────────────────────────
    tasks = []
    for i, combo in enumerate(combos):
        params = dict(zip(param_names, combo))
        name_parts = "_".join(f"{k}{str(v).replace('.', '_')}" for k, v in params.items())
        run_script = grid_dir / f"run_{name_parts}.py"
        modified = modify_script(original_source, params)
        run_script.write_text(modified, encoding="utf-8")

        relative_script = run_script.relative_to(project_dir)
        tasks.append((i, params, str(relative_script), bt_args, str(project_dir)))

    # ── Phase 2: Run in parallel ──────────────────────────────────────
    results = [None] * len(tasks)
    log_lines = []
    log_lines.append(f"Grid Search — {timestamp}")
    log_lines.append(f"Base script: {script_file}")
    log_lines.append(f"Parameters: {param_names}")
    log_lines.append(f"Args: {bt_args}")
    log_lines.append(f"Workers: {workers}")
    log_lines.append("=" * 70)

    completed = 0
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_single, task): task[0] for task in tasks}

        for future in as_completed(futures):
            idx, params, pnl, total, stderr, error = future.result()
            results[idx] = (params, pnl, total)
            completed += 1

            param_str = "  ".join(f"{k}={v}" for k, v in params.items())

            if error:
                print(f"  [{completed:>3d}/{len(combos)}]  {param_str:>40s}  ->  {error}")
                log_lines.append(f"\n--- [{idx+1}/{len(combos)}] {param_str} --- {error}")
            else:
                print(f"  [{completed:>3d}/{len(combos)}]  {param_str:>40s}  ->  {total:>10,.0f}")
                log_lines.append(f"\n--- [{idx+1}/{len(combos)}] {param_str} ---")
                log_lines.append(f"Total PnL: {total:,.0f}")
                for k, v in pnl.items():
                    if k != "TOTAL":
                        log_lines.append(f"  {k}: {v:,.0f}")
                if stderr:
                    log_lines.append(f"STDERR: {stderr}")

    # ── Phase 3: Leaderboard ──────────────────────────────────────────
    results = [r for r in results if r is not None]
    results.sort(key=lambda x: x[2], reverse=True)

    header = f"\n{'='*70}\n  LEADERBOARD (sorted by total PnL)\n{'='*70}"
    print(header)
    log_lines.append(header)

    for rank, (params, pnl, total) in enumerate(results[:20], 1):
        param_str = "  ".join(f"{k}={v}" for k, v in params.items())
        products = "  ".join(f"{k}:{v:,.0f}" for k, v in pnl.items() if k != "TOTAL")
        line = f"  #{rank:>2d}  {total:>10,.0f}  |  {param_str}  |  {products}"
        print(line)
        log_lines.append(line)

    if len(results) > 3:
        totals = [r[2] for r in results if r[2] != 0]
        if totals:
            top, median, bottom = max(totals), sorted(totals)[len(totals)//2], min(totals)
            stability = f"\n  Stability: best={top:,.0f}  median={median:,.0f}  worst={bottom:,.0f}"
            stability += f"\n  Range: {top-bottom:,.0f}  (smaller = more robust)"
            print(stability)
            log_lines.append(stability)
        else:
            msg = "\n  WARNING: All runs returned 0 PnL. Check backtester output."
            print(msg)
            log_lines.append(msg)

            last_combo = combos[-1]
            last_params = dict(zip(param_names, last_combo))
            name_parts = "_".join(f"{k}{str(v).replace('.', '_')}" for k, v in last_params.items())
            last_script = grid_dir / f"run_{name_parts}.py"
            relative_last = last_script.relative_to(project_dir)
            debug_cmd = [sys.executable, "-m", "prosperity3bt", str(relative_last)] + bt_args + ["--merge-pnl"]
            print(f"\n  Debug: running last combo with visible output...")
            print(f"  Command: {' '.join(debug_cmd)}")
            subprocess.run(debug_cmd, cwd=str(project_dir))

    # Save results log
    results_log.write_text("\n".join(log_lines), encoding="utf-8")
    print(f"\n  Results saved to: {results_log}")

    # Cleanup option
    print(f"  Grid scripts saved in: {grid_dir}")
    print(f"  (Delete with: rmdir /s /q {grid_dir})")


if __name__ == "__main__":
    main()
