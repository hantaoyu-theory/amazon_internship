#!/bin/bash
set -eu
source env.sh
for try in 1 2 3; do
 if python pipeline.py; then exit 0; fi
 echo "Worker error, retry $try after cooldown"
 sleep 90
done
echo 'Worker stopped after three retries. Inspect logs.'
exit 1
