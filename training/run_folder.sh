#!/bin/bash
# One images/ folder start to finish: old model test, train, new model test, real photos test.
# If the new model reads the real test photos worse than the old one, the old model is put back.
# Usage: bash training/run_folder.sh train2_chalk     Log: training/<folder>.log
cd /d/ocr_sp
F=$1
LOG=training/$F.log
note() { echo "$(date '+%d %b %H:%M') $*" >> $LOG; }
P="python -u training/image_sets.py --folders $F $IMG_ARGS"
app_score() { grep "^test" training/real_$1.txt | grep -o "photo: *[0-9]*" | grep -o "[0-9]*$"; }

note "0. cutting numbers (photos already cut are skipped)"
for i in 0 1; do $P --prep --shard $i/2 > training/${F}_prep_$i.log 2>&1 & done; wait
note "   strips: $(ls training/image_strips/train | grep -c "^${F}_billet")"

note "1. old model on $F test photos"
python training/test_all.py 2>&1 | grep "numbers" > training/real_${F}_before.txt
for i in 0 1; do $P --test --tag ${F}_before --shard $i/2 > training/${F}_test_before_$i.log 2>&1 & done; wait
python training/image_sets.py --summary ${F}_before >> $LOG
cat training/real_${F}_before.txt >> $LOG

note "2. training on $F + real photos, 1000 steps"
cp models/chalk_digits.pth models/chalk_digits_before_$F.pth
python -u training/train_chalk.py --resume --all --images --image-sets $F --always-save --steps 1000 --real-share 0.6 2>&1 | grep --line-buffered -v quantiz > training/${F}_train.log
grep "^\[\|saved" training/${F}_train.log >> $LOG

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
