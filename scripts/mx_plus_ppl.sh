#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

# COMMON_ARGS ++++++++++++++++++++++++++++++++++++++++++++
EVAL_SAMPLES=0 # set to 0 to evaluate all sample
COMMON_ARGS="--scale_bits 8 --block_size 32 --bfloat 16 --no_quantize_backprop --custom_cuda --eval_samples ${EVAL_SAMPLES}"
OUT_DIR=./ppl_out
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++

# OPT
OPT_PATH=${OPT_BASE_PATH:="facebook/opt"}-66b
for dataset in "wikitext2" "c4";do
  for seq_len in 1024 2048;do
    OUT=$OUT_DIR/$dataset/$seq_len
    mkdir -p $OUT
    for fmt in "fp8_e4m3" "fp6_e2m3" "fp4";do
      #MX+
      CMD="python opt.py ${OPT_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format ${fmt} --w_elem_format ${fmt} --a_mx_p --w_mx_p $COMMON_ARGS"
  
      echo $CMD
      $CMD | tee $OUT/opt-66b-${fmt}+.out
      echo '----------------------------------------'

      if [ "$fmt" = "fp4" ]; then
        #A-MXFP4+
        CMD="python opt.py ${OPT_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format ${fmt} --w_elem_format ${fmt} --a_mx_p $COMMON_ARGS"
    
        echo $CMD
        $CMD | tee $OUT/opt-66b-afp4+.out
        echo '----------------------------------------'

        #MXFP4++
        CMD="python opt.py ${OPT_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format ${fmt} --w_elem_format ${fmt} --a_mx_p --w_mx_p --mx_pp $COMMON_ARGS"
    
        echo $CMD
        $CMD | tee $OUT/opt-66b-fp4++.out
        echo '----------------------------------------'
      fi
    done
  done
done

#Llama-3
for size in 8B 70B;do
  LLAMA3_PATH=${LLAMA3_BASE_PATH:="meta-llama/Meta-Llama-3.1"}-${size}
  for dataset in "wikitext2" "c4";do
    for seq_len in 1024 2048;do
      OUT=$OUT_DIR/$dataset/$seq_len
      mkdir -p $OUT
      for fmt in "fp8_e4m3" "fp6_e2m3" "fp4";do
        # MX+
        CMD="python llama.py ${LLAMA3_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format ${fmt} --w_elem_format ${fmt} --a_mx_p --w_mx_p $COMMON_ARGS"
      
        echo $CMD
        $CMD | tee $OUT/llama-3.1-${size}-${fmt}+.out
        echo '----------------------------------------'

        if [ "$fmt" = "fp4" ]; then
          #A-MXFP4+
          CMD="python llama.py ${LLAMA3_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format ${fmt} --w_elem_format ${fmt} --a_mx_p $COMMON_ARGS"
      
          echo $CMD
          $CMD | tee $OUT/llama-3.1-${size}-afp4+.out
          echo '----------------------------------------'
  
          #MXFP4++
          CMD="python llama.py ${LLAMA3_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format ${fmt} --w_elem_format ${fmt} --a_mx_p --w_mx_p --mx_pp $COMMON_ARGS"
      
          echo $CMD
          $CMD | tee $OUT/llama-3.1-${size}-fp4++.out
          echo '----------------------------------------'
        fi
      done
    done
  done
done

# Mistral-7B
MISTRAL_PATH=${MISTRAL_BASE_PATH:="mistralai/Mistral-7B-v0.3"}
for dataset in "wikitext2" "c4";do
  for seq_len in 1024 2048;do
    OUT=$OUT_DIR/$dataset/$seq_len
    mkdir -p $OUT
    for fmt in "fp8_e4m3" "fp6_e2m3" "fp4";do
      # MX+
      CMD="python mistral.py ${MISTRAL_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format ${fmt} --w_elem_format ${fmt} --a_mx_p --w_mx_p $COMMON_ARGS"

      echo $CMD
      $CMD | tee $OUT/mistral-7B-${fmt}+.out
      echo '----------------------------------------'

      if [ "$fmt" = "fp4" ]; then
        #A-MXFP4+
        CMD="python mistral.py ${MISTRAL_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format ${fmt} --w_elem_format ${fmt} --a_mx_p $COMMON_ARGS"
      
        echo $CMD
        $CMD | tee $OUT/mistral-7B-afp4+.out
        echo '----------------------------------------'

        #MXFP4++
        CMD="python mistral.py ${MISTRAL_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format ${fmt} --w_elem_format ${fmt} --a_mx_p --w_mx_p --mx_pp $COMMON_ARGS"
      
        echo $CMD
        $CMD | tee $OUT/mistral-7B-fp4++.out
        echo '----------------------------------------'
      fi
    done
  done
done

# Phi-4
PHI4_PATH=${PHI4_BASE_PATH:="microsoft/phi-4"}
for dataset in "wikitext2" "c4";do
  for seq_len in 1024 2048;do
    OUT=$OUT_DIR/$dataset/$seq_len
    mkdir -p $OUT
    for fmt in "fp8_e4m3" "fp6_e2m3" "fp4";do
      # MX+
      CMD="python llama.py ${PHI4_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format ${fmt} --w_elem_format ${fmt} --a_mx_p --w_mx_p $COMMON_ARGS"
    
      echo $CMD
      $CMD | tee $OUT/phi-4-${fmt}+.out
      echo '----------------------------------------'

      if [ "$fmt" = "fp4" ]; then
        #A-MXFP4+
        CMD="python llama.py ${PHI4_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format ${fmt} --w_elem_format ${fmt} --a_mx_p $COMMON_ARGS"
      
        echo $CMD
        $CMD | tee $OUT/phi-4-afp4+.out
        echo '----------------------------------------'
  
        #MXFP4++
        CMD="python llama.py ${PHI4_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format ${fmt} --w_elem_format ${fmt} --a_mx_p --w_mx_p --mx_pp $COMMON_ARGS"
      
        echo $CMD
        $CMD | tee $OUT/phi-4-fp4++.out
        echo '----------------------------------------'
      fi
    done
  done
done

# Qwen-2.5
QWEN2_PATH=${QWEN2_BASE_PATH:="Qwen/Qwen2.5-14B-Instruct"}
for dataset in "wikitext2" "c4";do
  for seq_len in 1024 2048;do
    OUT=$OUT_DIR/$dataset/$seq_len
    mkdir -p $OUT
    for fmt in "fp8_e4m3" "fp6_e2m3" "fp4";do
      # MX+
      CMD="python llama.py ${QWEN2_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format ${fmt} --w_elem_format ${fmt} --a_mx_p --w_mx_p $COMMON_ARGS"
      
      echo $CMD
      $CMD | tee $OUT/qwen-2.5-14B-${fmt}+.out
      echo '----------------------------------------'

      if [ "$fmt" = "fp4" ]; then
        #A-MXFP4+
        CMD="python llama.py ${QWEN2_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format ${fmt} --w_elem_format ${fmt} --a_mx_p $COMMON_ARGS"
      
        echo $CMD
        $CMD | tee $OUT/qwen-2.5-14B-afp4+.out
        echo '----------------------------------------'
  
        #MXFP4++
        CMD="python llama.py ${QWEN2_PATH} --eval_dataset ${dataset} --seq_len ${seq_len} --a_elem_format ${fmt} --w_elem_format ${fmt} --a_mx_p --w_mx_p --mx_pp $COMMON_ARGS"
      
        echo $CMD
        $CMD | tee $OUT/qwen-2.5-14B-fp4++.out
        echo '----------------------------------------'
      fi
    done
  done
done
