#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

# COMMON_ARGS ++++++++++++++++++++++++++++++++++++++++++++
EVAL_SAMPLES=0 # set to 0 to evaluate all sample
OUT_DIR=./ppl_out
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++

# OPT
OPT_PATH=${OPT_BASE_PATH:="facebook/opt"}-66b
for dataset in "wikitext2" "c4";do
  for seq_len in 1024 2048;do
    OUT=$OUT_DIR/$dataset/$seq_len
    mkdir -p $OUT
    CMD="python opt.py ${OPT_PATH}  --eval_dataset ${dataset}  --seq_len ${seq_len}  --eval_samples ${EVAL_SAMPLES}  --base"

    echo $CMD
    $CMD | tee $OUT/opt-66b-base.out
    echo '----------------------------------------'
  done
done
    
#Llama-3
for size in 8B 70B;do
  LLAMA3_PATH=${LLAMA3_BASE_PATH:="meta-llama/Meta-Llama-3.1"}-${size}
  for dataset in "wikitext2" "c4";do
    for seq_len in 1024 2048;do
      OUT=$OUT_DIR/$dataset/$seq_len
      mkdir -p $OUT
      CMD="python llama.py ${LLAMA3_PATH} --eval_dataset ${dataset}  --seq_len ${seq_len}  --eval_samples ${EVAL_SAMPLES} --base"
    
      echo $CMD
      $CMD | tee $OUT/llama-3.1-${size}-base.out
      echo '----------------------------------------'
    done
  done
done


# Mistral-7B
MISTRAL_PATH=${MISTRAL_BASE_PATH:="mistralai/Mistral-7B-v0.3"}
for dataset in "wikitext2" "c4";do
  for seq_len in 1024 2048;do
    OUT=$OUT_DIR/$dataset/$seq_len
    mkdir -p $OUT
    CMD="python mistral.py  ${MISTRAL_PATH}  --eval_dataset ${dataset}  --seq_len ${seq_len}  --eval_samples ${EVAL_SAMPLES}  --base"

    echo $CMD
    $CMD | tee $OUT/mistral-7B-base.out
    echo '----------------------------------------'
  done
done

# Phi-4
PHI4_PATH=${PHI4_BASE_PATH:="microsoft/phi-4"}
for dataset in "wikitext2" "c4";do
  for seq_len in 1024 2048;do
    OUT=$OUT_DIR/$dataset/$seq_len
    mkdir -p $OUT
    CMD="python llama.py  ${PHI4_PATH}  --eval_dataset ${dataset}  --seq_len ${seq_len}  --eval_samples ${EVAL_SAMPLES}  --base"
  
    echo $CMD
    $CMD | tee $OUT/phi-4-base.out
    echo '----------------------------------------'
  done
done

# Qwen-2.5
QWEN2_PATH=${QWEN2_BASE_PATH:="Qwen/Qwen2.5-14B-Instruct"}
for dataset in "wikitext2" "c4";do
  for seq_len in 1024 2048;do
    OUT=$OUT_DIR/$dataset/$seq_len
    mkdir -p $OUT
    CMD="python llama.py ${QWEN2_PATH}  --eval_dataset ${dataset}  --seq_len ${seq_len}  --eval_samples ${EVAL_SAMPLES}  --base"
    
    echo $CMD
    $CMD | tee $OUT/qwen-2.5-14B-base.out
    echo '----------------------------------------'
  done
done
