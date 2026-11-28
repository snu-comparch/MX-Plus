#!/bin/bash

#####################################
# == Model list ==
#   ""facebook/deit-tiny-patch16-224" "facebook/deit-small-patch16-224" "microsoft/resnet-18", "microsoft/resnet-34"
#####################################

COMMON_ARGS="--do_eval --dataset_name ILSVRC/imagenet-1k --token ${HF_TOKEN} --remove_unused_columns False --trust_remote_code"
COMMON_QUANT_ARGS="--block_size 32 --bfloat 16 --custom_cuda --no_quantize_backprop --scale_bits 8 --a_elem_format fp4 --w_elem_format fp4 --quantize"

#####################################
#   1) Direct-cast Inference
#####################################
# 1-1) Baseline
for model in "facebook/deit-tiny-patch16-224" "facebook/deit-small-patch16-224" "microsoft/resnet-18" "microsoft/resnet-34" ; do
    OUT_DIR="./out/${model}/inference/base"
    mkdir -p ${OUT_DIR}

    CMD="python run_image_classification.py --model_name_or_path ${model} --output_dir ${OUT_DIR} ${COMMON_ARGS}"
    echo ${CMD}
    ${CMD} | tee ${OUT_DIR}/log.txt
    echo '----------------------------------------'
done

# 1-2) MXFP4
for model in "facebook/deit-tiny-patch16-224" "facebook/deit-small-patch16-224" "microsoft/resnet-18" "microsoft/resnet-34" ; do
    OUT_DIR="./out/${model}/inference/mxfp4"
    mkdir -p ${OUT_DIR}

    CMD="python run_image_classification.py --model_name_or_path ${model} --output_dir ${OUT_DIR} ${COMMON_ARGS} ${COMMON_QUANT_ARGS}"
    echo ${CMD}
    ${CMD} | tee ${OUT_DIR}/log.txt
    echo '----------------------------------------'
done
#
# 1-3) MXFP4+
for model in "facebook/deit-tiny-patch16-224" "facebook/deit-small-patch16-224" "microsoft/resnet-18" "microsoft/resnet-34" ; do
    OUT_DIR="./out/${model}/inference/mxfp4_plus"
    mkdir -p ${OUT_DIR}

    CMD="python run_image_classification.py --model_name_or_path ${model} --output_dir ${OUT_DIR} ${COMMON_ARGS} ${COMMON_QUANT_ARGS} --a_mx_p --w_mx_p"
    echo ${CMD}
    ${CMD} | tee ${OUT_DIR}/log.txt
    echo '----------------------------------------'
done

#####################################
#   2) Finetune
#####################################
EPOCHS=2
COMMON_TRAIN_ARGS="--do_train --overwrite_output_dir --learning_rate 5e-5 --num_train_epochs ${EPOCHS} --per_device_train_batch_size 32 --logging_strategy steps --logging_steps 10 --eval_strategy epoch --save_strategy epoch --load_best_model_at_end True --save_total_limit 3 --seed 1337"

# 2-1) MXFP4
for model in "facebook/deit-tiny-patch16-224" "facebook/deit-small-patch16-224" "microsoft/resnet-18" "microsoft/resnet-34" ; do
    OUT_DIR="./out/${model}/finetune_epochs_${EPOCHS}/mxfp4"
    mkdir -p ${OUT_DIR}
    
    CMD="python run_image_classification.py --model_name_or_path ${model} --output_dir ${OUT_DIR} ${COMMON_ARGS} ${COMMON_TRAIN_ARGS} ${COMMON_QUANT_ARGS}"
    echo ${CMD}
    ${CMD} | tee ${OUT_DIR}/log.txt
    echo '----------------------------------------'
done

# 2-2) MXFP4+
for model in "facebook/deit-tiny-patch16-224" "facebook/deit-small-patch16-224" "microsoft/resnet-18" "microsoft/resnet-34" ; do

   OUT_DIR="./out/${model}/finetune_epochs_${EPOCHS}/mxfp4_plus"
   mkdir -p ${OUT_DIR}
   
   CMD="python run_image_classification.py --model_name_or_path ${model} --output_dir ${OUT_DIR} ${COMMON_ARGS} ${COMMON_TRAIN_ARGS} ${COMMON_QUANT_ARGS} --a_mx_p --w_mx_p"
   echo ${CMD}
   ${CMD} | tee ${OUT_DIR}/log.txt
   echo '----------------------------------------'
done
