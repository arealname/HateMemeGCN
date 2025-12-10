#!/bin/sh
#BSUB -m gpu07                    # 明确调度空闲节点
#BSUB -gpu "num=1:mode=exclusive_process"  # 分配1张GPU卡
#BSUB -n 1
#BSUB -q gpu
#BSUB -o logs/%J.out
#BSUB -e logs/%J.out
#BSUB -J ctest

nvidia-smi >>out

python train.py --model_name CMGCN --dataset box_top10 --device "cuda:0"


# python boxes_class.py  

# python getViT.py