#!/bin/bash
# 3 Dec: train6_chalk, train7_chalk, train8_chalk one after another
cd /d/ocr_sp
for F in train6_chalk train7_chalk train8_chalk; do bash training/run_folder.sh $F; done
echo "$(date '+%d %b %H:%M') ALL FOLDERS DONE" >> training/train8_chalk.log
