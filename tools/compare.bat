@echo off
REM =============================================
REM  Strategy Comparator — runs all .py files in
REM  scripts\ and shows PnL leaderboard
REM =============================================
echo.
echo ============================================
echo   STRATEGY COMPARATOR
echo ============================================
echo.

setlocal enabledelayedexpansion

for %%f in (scripts\experimental\*.py) do (
    echo --- %%~nf ---
    python -m prosperity3bt scripts\experimental\%%~nxf 0 --data .\p4_data --merge-pnl --no-out 2>nul | findstr "Total profit"
    echo.
)

echo ============================================
echo   Done.
echo ============================================