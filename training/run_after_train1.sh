#!/bin/bash
# 3 Dec: after train1, the next folders one after another
cd /d/ocr_sp
until grep -q "TRAIN1 DONE" training/train1.log 2>/dev/null; do sleep 30; done
# train1 run did not compare by itself: before it the app read 87% of the real test photos
a=$(grep "^test" training/train1.log | grep -o "photo: *[0-9]*" | grep -o "[0-9]*$")
if [ -n "$a" ] && [ "$a" -lt 87 ]; then
    cp models/chalk_digits_before_train1.pth models/chalk_digits.pth
    echo "$(date '+%d %b %H:%M') real photos got worse (87% -> $a%): old model put back" >> training/train1.log
else
    echo "$(date '+%d %b %H:%M') real photos 87% -> $a%: new model kept" >> training/train1.log
fi
for F in train2_chalk train5_chalk; do bash training/run_folder.sh $F; done
echo "$(date '+%d %b %H:%M') ALL FOLDERS DONE" >> training/train2_chalk.log
