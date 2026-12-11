#!/bin/bash
# Job runner for the LARQL project.
# Runs any *.sh script placed in jobs/pending/ (one at a time, oldest first),
# writes its output to jobs/logs/<name>.log and its exit code to jobs/logs/<name>.status,
# then moves the script to jobs/done/. Stop with Ctrl+C.
cd "$(dirname "$0")" || exit 1
PROJECT="$(pwd)"
mkdir -p jobs/pending jobs/done jobs/logs
echo "[runner] watching $PROJECT/jobs/pending  (Ctrl+C to stop)"
while true; do
  next=$(ls -1tr jobs/pending/*.sh 2>/dev/null | head -1)
  if [ -n "$next" ]; then
    name=$(basename "$next" .sh)
    log="jobs/logs/$name.log"
    echo "[runner] $(date '+%H:%M:%S') start $name"
    echo "running" > "jobs/logs/$name.status"
    start=$(date +%s)
    ( cd "$PROJECT" && bash "$next" ) > "$log" 2>&1
    code=$?
    echo "exit=$code seconds=$(( $(date +%s) - start ))" > "jobs/logs/$name.status"
    mv "$next" "jobs/done/$name.sh"
    echo "[runner] $(date '+%H:%M:%S') done  $name (exit $code)"
  fi
  sleep 3
done
