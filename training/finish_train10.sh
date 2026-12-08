#!/bin/bash
# 5 Dec: the train10_chalk run was stopped by Claude Code after training (step 2) had finished,
# so this does run_folder.sh's steps 3 and 4 for it, then trains the new train9_chalk photos.
cd /d/ocr_sp
F=train10_chalk
LOG=training/$F.log
note() { echo "$(date '+%d %b %H:%M') $*" >> $LOG; }
P="python -u training/image_sets.py --folders $F --lengths 4-10 --prep-split all"
app_score() { grep "^test" training/real_$1.txt | grep -o "photo: *[0-9]*" | grep -o "[0-9]*$"; }

note "   (5 Dec: training finished 12:25, run was stopped; continuing from step 3)"
note "3. new model on $F test photos"
for i in 0 1; do $P --test --tag ${F}_after --shard $i/2 > training/${F}_test_after_$i.log 2>&1 & done; wait
python training/image_sets.py --summary ${F}_after >> $LOG

note "4. new model on the real labelled photos"
python training/test_all.py 2>&1 | grep "numbers" > training/real_${F}_after.txt
cat training/real_${F}_after.txt >> $LOG
b=$(app_score ${F}_before); a=$(app_score ${F}_after)
if [ -n "$a" ] && [ -n "$b" ] && [ "$a" -lt "$b" ]; then
    cp models/chalk_digits_before_$F.pth models/chalk_digits.pth
    note "   real photos got worse ($b% -> $a%): old model put back"
else
    note "   real photos $b% -> $a%: new model kept"
fi
note "$F DONE"

echo "$(date '+%d %b %H:%M') RERUN with the new photos (5 Dec)" >> training/train9_chalk.log
bash training/run_train9.sh
