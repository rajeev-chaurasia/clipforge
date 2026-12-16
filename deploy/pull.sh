#!/usr/bin/env bash
# Copies the run's results from the GPU machine every few minutes while it
# works, so losing the machine loses only the film in progress. Audio and the
# source videos stay on the machine.
#   deploy/pull.sh IP [RUN]
set -uo pipefail
IP=${1:?ip}
RUN=${2:-run-full}
SSH="ssh -i var/ssh/id -o UserKnownHostsFile=var/ssh/known_hosts -o ConnectTimeout=20"
mkdir -p "var/$RUN"
while true; do
  rsync -a -e "$SSH" --exclude audio/ "clipforge@$IP:$RUN/" "var/$RUN/" 2>/dev/null
  rsync -a -e "$SSH" "clipforge@$IP:full.log" "var/$RUN.log" 2>/dev/null
  grep -q "^== .* done$" "var/$RUN.log" 2>/dev/null && { echo "run finished"; break; }
  sleep 240
done
