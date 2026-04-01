#!/bin/bash
DAY=$(cat .current_day 2>/dev/null || echo 1)

if [ "$DAY" -gt 10 ]; then
  echo "All 10 days complete!"
  exit 0
fi

echo "=============================="
echo "Running Day $DAY - $(date)"
echo "=============================="

claude --print "Read plan.md carefully. Find the task for Day $DAY and implement it fully.
After completing the code/files, run: git add -A && git commit -m 'Day $DAY: <short task name>' && git push origin main
Be thorough — implement everything described for Day $DAY."

echo $((DAY + 1)) > .current_day
echo "Day $DAY done!"
