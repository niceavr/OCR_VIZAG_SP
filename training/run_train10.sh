#!/bin/bash
# 4 Dec: the user's images/train10_chalk (4-10 digit hand-drawn chalk, 800 train + 200 test).
# User asked to train on all of its photos, so test strips are cut and trained on too (--all).
cd /d/ocr_sp
IMG_ARGS="--lengths 4-10 --prep-split all" bash training/run_folder.sh train10_chalk
