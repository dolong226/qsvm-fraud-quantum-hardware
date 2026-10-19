#!/usr/bin/env bash
# 19/10 16:05: part 2 split at a fixed point. The team member measures circuits 0..2640 (--range 0:2641), this
# machine 2641..3659 from the end (--range 2641:3660 --reverse). Keep p2r alive; it exits by itself when its share is
# done (a restart then exits at once). Ends when finish_chip.sh puts the STOP file.
cd /d/Repositories/HVTC || exit 1
LOG=runs/ops.log
RV=runs/qi/tuna17-locked-train-w2-p2r
running() { powershell -NoProfile -c "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ? { \$_.CommandLine -like '*$1*' }).Count" | tr -d '\r'; }
log() { echo "$(date '+%d/%m %H:%M') [w2b] $*" >> "$LOG"; }
log "watchdog2b start (p2r --range 2641:3660 --reverse)"
while true; do
  if [ -e $RV/STOP ]; then log "STOP file, watchdog2b exits"; exit 0; fi
  if [ "$(running tuna17-locked-train-w2-p2r)" = 0 ]; then
    # once the member's results are unzipped here, drop the range: p2r then fills any gap below 2641 (from the end),
    # and finish_chip.sh stops it as soon as every train row is measured
    if [ -s runs/qi/tuna17-locked-train-w2-p2/results.jsonl ]; then R=""; else R="--range 2641:3660"; fi
    [ -z "$R" ] && log "member results present: p2r without range (fills gaps until finisher stops it)"
    PYTHONUNBUFFERED=1 ./venv-qi/Scripts/python.exe scripts/qi_run.py --run tuna17-locked-train-w2-p2r $R \
      --reverse --bit-order --readout-cal 50 --poll 30 >> $RV/run.log 2>&1 &
  fi
  sleep 300
done
