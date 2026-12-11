#!/bin/bash
# Usage (from a job): bash ec2/run_remote.sh <name> '<command run in ~/larql-biomedical-editing on EC2>'
# Pushes scripts/, runs the command detached (nohup) so SSH drops don't kill it, waits for it,
# then pulls results/ and patches/ back to this Mac. Remote log: ~/larql-biomedical-editing/logs/<name>.log
name="$1"; cmd="$2"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o LogLevel=ERROR larql-ec2"
RS="rsync -a -e 'ssh -o BatchMode=yes -o LogLevel=ERROR'"
eval $RS scripts src reproduce larql-ec2:larql-biomedical-editing/
# Restart-safe: if this job was already launched on EC2 (its remote log exists), don't launch it again;
# just wait for it to finish and pull the results. Retries until SSH gives a definite answer.
while true; do
  state=$($SSH "test -f larql-biomedical-editing/logs/$name.log && echo started || echo new" 2>/dev/null)
  [ "$state" = started ] || [ "$state" = new ] && break
  echo "waiting for EC2 to answer..."; sleep 60
done
if [ "$state" = started ]; then
  echo "$name already launched on EC2; waiting for it to finish"
else
  $SSH "cd larql-biomedical-editing && mkdir -p logs results patches && \
    nohup bash -c '. .venv/bin/activate; $cmd; echo EXIT=\$? > logs/$name.done' > logs/$name.log 2>&1 &"
  echo "started $name on EC2"
fi
while true; do
  sleep 60
  $SSH "test -f larql-biomedical-editing/logs/$name.done" 2>/dev/null && break
done
$SSH "cat larql-biomedical-editing/logs/$name.done; tail -40 larql-biomedical-editing/logs/$name.log"
eval $RS --exclude memit_stats larql-ec2:larql-biomedical-editing/results/ results/
eval $RS larql-ec2:larql-biomedical-editing/patches/ patches/
