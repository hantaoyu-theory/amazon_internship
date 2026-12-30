#!/bin/bash
set -eu
source env.sh
exec 9>runs/monitor.lock
flock -n 9 || exit 0
while [ "$(date +%s)" -lt "$(date -d '2026-12-26T21:45:00-05:00' +%s)" ] && [ ! -e STOP ]; do
  if ! test -e runs/select73/summary.json && test -s runs/pool.jsonl; then python select_pool.py >logs/preview.log; fi
  python summarize.py
  if test -s runs/finished; then python build_paper.py; exit 0; fi
  sleep 240
done
