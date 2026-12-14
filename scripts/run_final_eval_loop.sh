#!/usr/bin/env bash
# Runs scripts/final_eval.py until every question is answered and judged; waits 30 min whenever a free-tier
# daily quota (Groq: exit 3, Gemini: exit 4) or another error stops it. Log: reports/final_eval/run.log
cd "$(dirname "$0")/.."
for i in $(seq 1 200); do
  python -I scripts/final_eval.py >> reports/final_eval/run.log 2>&1
  code=$?
  [ $code -eq 0 ] && { echo "DONE $(date)" >> reports/final_eval/run.log; exit 0; }
  echo "paused (exit $code) $(date) - retrying in 30 min" >> reports/final_eval/run.log
  sleep 1800
done
