#!/usr/bin/env bash
# 19/10 afternoon: finish the chip work without anyone watching.
# 1. Wait until every train row has all three bases in some run (part 1, p2 = the team member's file once it is
#    unzipped into runs/qi/tuna17-locked-train-w2-p2, p2r = this machine from the other end).
# 2. Then stop p2r cleanly (STOP file, collect its queued batches) and run the final chip-trained evaluation on valid.
# 3. Then measure the test sample on the chip until complete (measurement only; scoring test is the team's call),
#    and pack the chip data. Log: runs/ops.log; evaluation output: runs/eval_chip_trained.log
cd /d/Repositories/HVTC || exit 1
LOG=runs/ops.log
RV=runs/qi/tuna17-locked-train-w2-p2r; TE=runs/qi/tuna17-locked-test500-w2
PYQ=./venv-qi/Scripts/python.exe; PYS=./venv-quafu/Scripts/python.exe
count() { powershell -NoProfile -c "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ? { \$_.CommandLine -like '*$1*' }).Count" | tr -d '\r'; }
kill_run() { powershell -NoProfile -c "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ? { \$_.CommandLine -like '*$1*' } | % { Stop-Process -Id \$_.ProcessId -Force }"; }
missing() { $PYS scripts/chip_status.py --missing "$1" 2>/dev/null | tail -1 | tr -d '\r'; }
log() { echo "$(date '+%d/%m %H:%M') [fin] $*" >> "$LOG"; }

RD=runs/qi/tuna17-locked-train-w2-redo100

log "finisher start (train missing $(missing train), redo100 missing $(missing redo))"
# 19/10 19:31: the 50 part-2 rows of calibration window 100 (qubit 12 P(1|1) 0.795 < 0.8) are re-measured in redo100
# (locked_design amendment_drift_window_p2_100); keep that run alive, and evaluate only when it is complete too
while [ "$(missing train)" != "0" ] || [ "$(missing redo)" != "0" ]; do
  if [ "$(missing redo)" != "0" ] && [ "$(count tuna17-locked-train-w2-redo100)" = 0 ]; then
    log "redo100 not running (missing $(missing redo) rows): start/restart"
    PYTHONUNBUFFERED=1 $PYQ scripts/qi_run.py --run tuna17-locked-train-w2-redo100 --bit-order --readout-cal 50 --poll 30 \
      >> $RD/run.log 2>&1 &
  fi
  sleep 300
done
log "train and redo100 complete: stop p2r and collect its queued batches"
touch $RV/STOP
kill_run tuna17-locked-train-w2-p2r
sleep 5
PYTHONUNBUFFERED=1 $PYQ scripts/qi_run.py --run tuna17-locked-train-w2-p2r --reverse --bit-order --readout-cal 50 --poll 30 \
  --submit-for 0 >> $RV/run.log 2>&1
log "p2r collected; final chip-trained evaluation on valid"
PYTHONIOENCODING=utf-8 $PYS scripts/eval_chip_trained.py --valid-run runs/qi/tuna17-locked-valid500-w2 \
  > runs/eval_chip_trained.log 2>&1
log "evaluation done (runs/eval_chip_trained.csv, .log); test sample measurement starts"
rm -f $TE/STOP
last=""; same=0
while [ "$(missing test)" != "0" ]; do
  if [ "$(count tuna17-locked-test500-w2)" = 0 ]; then
    m=$(missing test)
    # qi_run exits only when every circuit came back; rows still missing then mean failed circuits: stop and report
    if [ "$m" = "$last" ]; then same=$((same + 1)); else same=0; fi
    if [ "$same" -ge 3 ]; then log "test500 keeps stopping with $m rows missing (failed circuits?): see $TE/run.log"; break; fi
    last=$m
    log "test500 not running (missing $m rows): start/restart"
    PYTHONUNBUFFERED=1 $PYQ scripts/qi_run.py --run tuna17-locked-test500-w2 --samples runs/samples/test500_v1.csv \
      --bit-order --readout-cal 50 --poll 30 >> $TE/run.log 2>&1 &
  fi
  sleep 300
done
log "test sample complete on the chip (not scored); packing chip data"
$PYS scripts/pack_chip_data.py >> "$LOG" 2>&1
log "finisher done"
