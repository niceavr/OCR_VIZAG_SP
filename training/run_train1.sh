#!/bin/bash
# 3 Dec: train1 only, start to finish. Log: training/train1.log
cd /d/ocr_sp
LOG=training/train1.log
note() { echo "$(date '+%d %b %H:%M') $*" >> $LOG; }
P="python -u training/image_sets.py --folders train1"

note "1. old model on train1 test photos"
for i in 0 1; do $P --test --tag train1_before --shard $i/2 > training/train1_test_before_$i.log 2>&1 & done; wait
python training/image_sets.py --summary train1_before >> $LOG

note "2. training on train1 (398 strips) + real photos, 1000 steps"
cp models/chalk_digits.pth models/chalk_digits_before_train1.pth
python -u training/train_chalk.py --resume --all --images --image-sets train1 --always-save --steps 1000 --real-share 0.6 2>&1 | grep --line-buffered -v quantiz > training/train1_train.log
grep "^\[\|saved" training/train1_train.log >> $LOG

note "3. new model on train1 test photos"
for i in 0 1; do $P --test --tag train1_after --shard $i/2 > training/train1_test_after_$i.log 2>&1 & done; wait
python training/image_sets.py --summary train1_after >> $LOG

note "4. new model on the real labelled photos (before: test 87% / train 88% app)"
python training/test_all.py 2>&1 | grep -v quantiz | grep "numbers" >> $LOG
note "TRAIN1 DONE"
