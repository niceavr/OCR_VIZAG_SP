#!/bin/bash
# 3 Dec night: train6_chalk stopped at step ~500 (6:33 PM), model put back; redo 6, then 7, 8.
cd /d/ocr_sp
( while true; do echo "$(date '+%H:%M') $(powershell -NoProfile -c '[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024)') MB free" >> training/mem.log; sleep 300; done ) &
MEM=$!
echo "---- restarted $(date '+%d %b %H:%M') ----" >> training/train6_chalk.log
for F in train6_chalk train7_chalk train8_chalk; do bash training/run_folder.sh $F; done
echo "$(date '+%d %b %H:%M') ALL DONE" >> training/run_678b.log
kill $MEM
