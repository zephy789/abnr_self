# >>> conda initialize >>>                                                                                                         
# !! Contents within this block are managed by 'conda init' !!                                                                     
__conda_setup="$('/LocalSSD/miniforge3/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"                                               
if [ $? -eq 0 ]; then                                                                                                              
    eval "$__conda_setup"                                                                                                          
else                                                                                                                               
    if [ -f "/LocalSSD/miniforge3/etc/profile.d/conda.sh" ]; then                                                                  
        . "/LocalSSD/miniforge3/etc/profile.d/conda.sh"                                                                            
    else                                                                                                                           
        export PATH="/LocalSSD/miniforge3/bin:$PATH"                                                                               
    fi                                                                                                                             
fi                                                                                                                                 
unset __conda_setup                                                                                                                
# <<< conda initialize <<<

# 经过初始化以后，可以正常使用conda
conda activate sxq_mmdet
# conda activate fzy_ft
# conda activate wcy-ftmm
cd /GPUCloud_Data/oritek_datasets/user-fs/x0352/work/demo/work_on2/fangtian
export TRAIN_DATA_ROOT_PREFIX=/home/
#export CUDA_VISIBLE_DEVICES=0,1,2,3
PORT=29506 ./tools/dist_train.sh adas_projects/configs/x0352/mod_sod_spc022/adas_ab_0428_from_rb_update_aeb_ft_spc020.py 1