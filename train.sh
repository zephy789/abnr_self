#!/bin/bash
var1=0
while [ $var1 -gt 0 ]
do
    echo $var1
    var1=$(($var1-1))
    sleep 1
done
CUDA_VISIBLE_DEVICES=0 python3 train.py -opt /defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/options/train/ABNR/train_abnr_ph0_art.yml
# CUDA_VISIBLE_DEVICES=7 python3 train.py -opt /defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/options/train/ABNR/train_20260618_B_fp_fromscratch_hidden_colorloss.yml
# python3 rm_rep.py
# CUDA_VISIBLE_DEVICES=7 python3 train_quant.py -opt /LocalSSD/h0256/ABNR/options/train/QAT/train_abnr_ph1_w8f8.yml