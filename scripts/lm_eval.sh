#!/bin/bash
export TOKENIZERS_PARALLELISM=false

# COMMON_ARGS ++++++++++++++++++++++++++++++++++++++++++++
DTYPE=bfloat16
SHOTS=0
tasks="hendrycksTest-college_computer_science,hendrycksTest-international_law,hendrycksTest-jurisprudence,lambada_openai,arc_challenge,arc_easy" 
schemes=(
  "base" 
  "mxfp4++"
  "mxfp4_a+"
  "mxfp4+"
  "mxfp4"
  "mxfp8+"
  "mxfp8"
  "mxfp6+"
  "mxfp6"
)
OUT_DIR=./lm_eval_out
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++
mkdir -p $OUT_DIR

# OPT (w/ Accelerate)
OPT_PATH=${OPT_BASE_PATH:="facebook/opt"}-66b
for scheme in "${schemes[@]}";do
  model_args=pretrained=${OPT_PATH},use_accelerate=True,device_map_option="auto",dtype=${DTYPE},batch_size=2,scheme=$scheme

  python ../lm_eval/main.py \
      --model hf-causal-experimental \
      --model_args ${model_args} \
      --tasks ${tasks} \
      --num_fewshot $SHOTS \
      --no_cache \
      --device cuda | tee $OUT_DIR/opt-66b-${scheme}.out
done

# Llama-3.1-8B
LLAMA3_PATH=${LLAMA3_BASE_PATH:="meta-llama/Meta-Llama-3.1"}-8B
for scheme in "${schemes[@]}";do
  model_args=pretrained=${LLAMA3_PATH},dtype=${DTYPE},scheme=${scheme}

  python ../lm_eval/main.py \
      --model hf-causal \
      --model_args ${model_args} \
      --tasks ${tasks} \
      --num_fewshot $SHOTS \
      --no_cache \
      --device cuda | tee $OUT_DIR/llama-3.1-8B-${scheme}.out
done

# Llama-3.1-70B (w/ Accelerate)
LLAMA3_PATH=${LLAMA3_BASE_PATH:="meta-llama/Meta-Llama-3.1"}-70B
for scheme in "${schemes[@]}";do
  model_args=pretrained=${LLAMA3_PATH},use_accelerate=True,device_map_option="auto",dtype=${DTYPE},batch_size=2,scheme=$scheme
  
  python ../lm_eval/main.py \
      --model hf-causal-experimental \
      --model_args ${model_args} \
      --tasks ${tasks} \
      --num_fewshot $SHOTS \
      --no_cache \
      --device cuda | tee $OUT_DIR/llama-3.1-70B-${scheme}.out
done

#Mistral
MISTRAL_PATH=${MISTRAL_BASE_PATH:="mistralai/Mistral-7B-v0.3"}
for scheme in "${schemes[@]}";do
  model_args=pretrained=${MISTRAL_PATH},dtype=${DTYPE},scheme=${scheme}

  python ../lm_eval/main.py \
      --model hf-causal \
      --model_args ${model_args} \
      --tasks ${tasks} \
      --num_fewshot $SHOTS \
      --no_cache \
      --device cuda | tee $OUT_DIR/mistral-7B-${scheme}.out
done

#Phi-4
PHI4_PATH=${PHI4_BASE_PATH:="microsoft/phi-4"}
for scheme in "${schemes[@]}";do
  model_args=pretrained=${PHI4_PATH},dtype=${DTYPE},scheme=${scheme},batch_size=2

  python ../lm_eval/main.py \
      --model hf-causal \
      --model_args ${model_args} \
      --tasks ${tasks} \
      --num_fewshot $SHOTS \
      --no_cache \
      --device cuda | tee $OUT_DIR/phi-4-${scheme}.out
done

#Qwen2.5
QWEN2_PATH=${QWEN2_BASE_PATH:="Qwen/Qwen2.5-14B-Instruct"}
for scheme in "${schemes[@]}";do
  model_args=pretrained=${QWEN2_PATH},dtype=${DTYPE},scheme=${scheme},batch_size=2

  python ../lm_eval/main.py \
      --model hf-causal \
      --model_args ${model_args} \
      --tasks ${tasks} \
      --num_fewshot $SHOTS \
      --no_cache \
      --device cuda | tee $OUT_DIR/qwen-2.5-14B-${scheme}.out
done
