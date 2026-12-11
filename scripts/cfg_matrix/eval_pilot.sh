#!/bin/bash
set -u
CK=/home/data/flashvla/train_cfg_n4c10/checkpoints
bash /home/data/flashvla/eval_cfg_cell.sh "$CK/010000/pretrained_model" pilot_n4c10_10k 10
bash /home/data/flashvla/eval_cfg_cell.sh "$CK/005000/pretrained_model" pilot_n4c10_5k 10
