# IMC Prosperity 4 — Team Workspace

## Folder Structure

```
prosp4/
├── scripts/           ← ALL trading algorithms go here
│   ├── trader.py      ← main submission strategy
│   └── experimental/  ← experimental strategies (don't submit these)
├── ├── p4_data/           ← market data from Prosperity 4
│   └── round0/        ← NOTE: "round0" not "round_0"
│       ├── prices_round_0_day_-2.csv
│       ├── prices_round_0_day_-1.csv
│       ├── trades_round_0_day_-2.csv
│       └── trades_round_0_day_-1.csv
├── notebooks/         ← Jupyter analysis notebooks
├── backtests/         ← output logs (auto-created by backtester)
├── lib/
│   └── prosperity3bt/ ← backtester source (jmerle's P3, works for P4)
├── run.bat            ← shortcut to run backtester
├── datamodel.py       ← official P4 datamodel (DO NOT EDIT)
└── README.md          ← you are here
```

## First-Time Setup

```powershell
# 1. Clone repo / pull latest
cd C:\Users\<you>\prosp4

# 2. Create virtual environment (only once)
python -m venv venv
venv\Scripts\activate

# 3. Install dependencies
pip install jsonpickle orjson tqdm ipython numpy pandas matplotlib

# 4. Install backtester from source
cd lib\prosperity3bt
pip install -e .
cd ..\..

# 5. Verify it works
run trader.py 0 --data .\p4_data
```

## Running the Backtester

The `run.bat` script auto-prepends `scripts\` to your algorithm path.

```powershell
# Basic: run trader.py on all days in round 0
run trader.py 0 --data .\p4_data

# Specific day only
run trader.py 0--1 --data .\p4_data

# Multiple days
run trader.py 0--2 0--1 --data .\p4_data

# Merge PnL across days into single total
run trader.py 0 --data .\p4_data --merge-pnl

# Conservative fill mode (recommended for validation)
run trader.py 0 --data .\p4_data --match-trades worse

# Open result in visualizer automatically
run trader.py 0 --data .\p4_data --vis

# Save output to custom file
run trader.py 0 --data .\p4_data --out my_test.log

# Skip saving output log
run trader.py 0 --data .\p4_data --no-out

# Run experimental strategy
run experimental\test_strat.py 0 --data .\p4_data
```

## Backtester Flags Reference

| Flag                    | What it does                                              |
|-------------------------|-----------------------------------------------------------|
| `--data <path>`         | Use custom data directory (required for P4 data)          |
| `--merge-pnl`           | Sum PnL across all days into one number                   |
| `--vis`                 | Auto-open results in jmerle's web visualizer              |
| `--out <file>`          | Write output log to specific file                         |
| `--no-out`              | Don't save output log at all                              |
| `--match-trades all`    | (default) Fill on trades at equal or worse prices         |
| `--match-trades worse`  | Fill only on trades at strictly worse prices (realistic)  |

## Important Rules from IMC

- **Allowed libraries:** pandas, NumPy, statistics, math, typing, jsonpickle, 
  and all standard Python 3.12 libraries. NOTHING ELSE.
- **Trader class must have:** `run()` method (always) + `bid()` method (for Round 2, 
  but safe to include in every submission).
- **Return format:** `return result, conversions, traderData`
- **Timeout:** `run()` must complete within 900ms per call.
- **Position limits:** If total buy (or sell) orders for a product COULD exceed 
  the limit if ALL filled, ALL orders for that product are cancelled. Not just 
  the excess — everything.
- **DO NOT edit `datamodel.py`** — it must match the official Prosperity 4 version.

## Backtester Limitations (Know These!)

The backtester CANNOT:
- Simulate hidden bot behaviors (taker bots, "Olivia" patterns)
- Handle conversions accurately
- Model realistic fill probability on passive orders

Always validate final strategies by **submitting on the Prosperity website**.
Use `--match-trades worse` for more conservative/realistic local testing.

## Adding New Round Data

1. Download price + trade CSVs from Prosperity website
2. Create folder: `p4_data\roundN\`
3. Put CSVs directly inside (NO day subfolders):
4. File naming must be: `prices_round_N_day_X.csv` and `trades_round_N_day_X.csv`
5. Folder naming must be: `roundN` (no underscore, no space)
6. Add product limits in `lib\prosperity3bt\data.py` (search for `LIMITS`)

## Team Workflow

1. Work on strategies in `scripts/`
2. Backtest locally with `run.bat`
3. Validate on Prosperity website before each round deadline
4. Never optimize purely for backtester score — it overfits
5. Keep analysis notebooks in `notebooks/`