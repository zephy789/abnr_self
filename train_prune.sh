# # !/bin/bash
# var1=36000
# while [ $var1 -gt 0 ]
# do
#     echo $var1
#     var1=$(($var1-1))
#     sleep 1
# done

CUDA_VISIBLE_DEVICES=6 python3 train_prune.py -opt ~/PROJ/01_code/Oritek-master-Pruning/options/train/prune/train_TNR_WDR_es3_Ph3_mix.yml
# CUDA_VISIBLE_DEVICES=0 python3 train.py -opt ~/01_code/Oritek-master/options/train/OpticalFlow/train_TNR_WDR_es3_Ph2.ymlC