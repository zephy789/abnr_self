#!/bin/bash
var1=0
while [ $var1 -gt 0 ]
do
    echo $var1
    var1=$(($var1-1))
    sleep 1
done
CUDA_VISIBLE_DEVICES=0 python3 test.py -opt /defaultShare/oritek_datasets/user-fs/c0367/01_code/Oritek-master-ABNR/options/test/ABNR/test_abnr_imx385_fp.yml   # test_abnr_imx385  test_abnr_imx385_fp
