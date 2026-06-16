#!/bin/bash
# Daily odds refresh for WC 2026 predictions
# Called by cron — logs output to data/processed/refresh_log.txt

cd /Users/prattkk/fifa2026 || exit 1

LOG="data/processed/refresh_log.txt"
echo "===== $(date) =====" >> "$LOG"
python3 scripts/12_refresh_odds.py >> "$LOG" 2>&1
echo "" >> "$LOG"
