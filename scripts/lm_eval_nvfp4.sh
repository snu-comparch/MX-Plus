#!/bin/bash
export TOKENIZERS_PARALLELISM=false

# COMMON_ARGS ++++++++++++++++++++++++++++++++++++++++++++
DTYPE=bfloat16
SHOTS=0
tasks="hendrycksTest-college_computer_science,hendrycksTest-international_law,hendrycksTest-jurisprudence,lambada_openai,arc_challenge,arc_easy" 
schemes=(
  "nvfp4"
  "nvfp4+"
)

OUT_DIR=./lm_eval_out
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++
mkdir -p $OUT_DIR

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
