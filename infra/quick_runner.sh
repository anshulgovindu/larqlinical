#!/bin/bash
# Second, independent runner for short status checks (jobs/quick/*.sh), so they don't
# wait behind the long jobs in jobs/pending/. Same logging as runner.sh. Stop with Ctrl+C.
cd "$(dirname "$0")" || exit 1
mkdir -p jobs/quick jobs/done jobs/logs
echo "[quick] watching $(pwd)/jobs/quick  (Ctrl+C to stop)"
while true; do
  next=$(ls -1tr jobs/quick/*.sh 2>/dev/null | head -1)
  if [ -n "$next" ]; then
    name=q_$(basename "$next" .sh)
    echo "running" > "jobs/logs/$name.status"
    start=$(date +%s)
    bash "$next" > "jobs/logs/$name.log" 2>&1
    echo "exit=$? seconds=$(( $(date +%s) - start ))" > "jobs/logs/$name.status"
    mv "$next" "jobs/done/$name.sh"
    echo "[quick] $(date '+%H:%M:%S') done $name"
  fi
  sleep 3
done
