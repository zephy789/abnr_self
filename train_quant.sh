# !/bin/bash
var1=0
while [ $var1 -gt 0 ]
do
    echo $var1
    var1=$(($var1-1))
    sleep 1
done
# CUDA_VISIBLE_DEVICES=4 python3 rm_rep.py
# CUDA_VISIBLE_DEVICES=0 python3 train_quant.py -opt /home/b0250/01_code/Oritek-master-Pruning/options/train/distiller/train_TNR_WDR_es3_Ph3_mix_fix.yml
# CUDA_VISIBLE_DEVICES=0 python3 train_quant.py -opt /home/b0250/01_code/Oritek-master-Pruning/options/train/distiller/train_TNR_WDR_es3_Ph3_mix_fix_w8.yml
# CUDA_VISIBLE_DEVICES=0 python3 train_quant.py -opt /home/b0250/01_code/Oritek-master-Pruning/options/train/distiller/train_TNR_WDR_es3_Ph3_mix_fix_w8f8.yml
# python3 rm_rep.py
# CUDA_VISIBLE_DEVICES=0 python3 train_quant.py -opt /home/b0250/01_code/Oritek-master-Pruning/options/train/distiller/train_TNR_WDR_es3_Ph3_mix_fix_copy.yml
# CUDA_VISIBLE_DEVICES=0 python3 train_quant.py -opt /home/b0250/01_code/Oritek-master-Pruning/options/train/distiller/train_TNR_WDR_es3_Ph3_mix_fix_w8f8_copy3.yml
# python3 rm_rep.py
# CUDA_VISIBLE_DEVICES=1 python3 train_quant.py -opt /home/b0250/01_code/Oritek-master-Pruning/options/train/distiller/train_TNR_WDR_es3_Ph3_mix_fix_w8.yml
# CUDA_VISIBLE_DEVICES=1 python3 train_quant.py -opt /home/b0250/01_code/Oritek-master-Pruning/options/train/distiller/train_TNR_WDR_es3_Ph3_mix_fix_w8f8_copy3.yml

# CUDA_VISIBLE_DEVICES=6 python3 train_quant.py -opt /defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/options/train/ABNR/train_abnr_ph1_w8f16_conv4outc_only.yml
CUDA_VISIBLE_DEVICES=7 python3 train_quant.py -opt /defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/options/train/ABNR/train_abnr_ph1_w8f16.yml