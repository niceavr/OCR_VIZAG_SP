#!/bin/bash
# 4 Dec: the user's own images/train9_chalk (4-10 digit hand-drawn chalk), train and test on it.
# 5 Dec: user put new photos in (800 train / 100 validation / 100 test, label column billet_number);
# the 4 Dec strips were moved to training/image_strips_old_train9_dec04 so everything is cut fresh.
cd /d/ocr_sp
IMG_ARGS="--lengths 4-10" bash training/run_folder.sh train9_chalk
