#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

# COMMON_ARGS ++++++++++++++++++++++++++++++++++++++++++++
EVAL_SAMPLES=0 # set to 0 to evaluate all sample
COMMON_ARGS="--scale_bits 8 --block_size 32 --bfloat 16 --no_quantize_backprop --custom_cuda --eval_samples ${EVAL_SAMPLES}"
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++

#Llama-3
for size in 8B 70B;do
  LLAMA3_PATH=${LLAMA3_BASE_PATH:="meta-llama/Meta-Llama-3.1"}-${size}
  for dataset in "wikitext2";do
    for seq_len in 2048;do
      # A8W4
      CMD="python llama.py ${LLAMA3_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format fp8_e4m3 --w_elem_format fp4 $COMMON_ARGS"
    
      echo $CMD
      $CMD 
      echo '----------------------------------------'

      # A8W4+
      CMD="python llama.py ${LLAMA3_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format fp8_e4m3 --w_elem_format fp4 --w_mx_p $COMMON_ARGS"
    
      echo $CMD
      $CMD 
      echo '----------------------------------------'
    done
  done
done

# Mistral-7B
MISTRAL_PATH=${MISTRAL_BASE_PATH:="mistralai/Mistral-7B-v0.3"}
for dataset in "wikitext2";do
  for seq_len in 2048;do
    # A8W4
    CMD="python mistral.py ${MISTRAL_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format fp8_e4m3 --w_elem_format fp4 $COMMON_ARGS"

    echo $CMD
    $CMD
    echo '----------------------------------------'

    # A8W4+
    CMD="python mistral.py ${MISTRAL_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format fp8_e4m3 --w_elem_format fp4 --w_mx_p $COMMON_ARGS"

    echo $CMD
    $CMD
    echo '----------------------------------------'
  done
done
