# MX+: Pushing the Limits of Microscaling Formats for Efficient Large Language Model Serving

Link to the [paper](https://dl.acm.org/doi/10.1145/3725843.3756118).


![](figures/overview.png)

This repository contains the code for the MICRO'25 paper `MX+: Pushing the
Limits of Microscaling Formats for Efficient Large Language Model Serving`. 

## Abstract
Reduced-precision data formats are crucial for cost-effective serving of large
language models (LLMs). While numerous reduced-precision formats have been
introduced thus far, they often require intrusive modifications to the software
frameworks or are rather unconventional for widespread adoption across hardware
vendors. In this paper, we instead focus on recent industry-driven variants of
block floating-point (BFP) formats and conduct a comprehensive analysis to
push their limits for efficient LLM serving. Our analysis shows that existing
ultra low-bit BFP variants struggle to provide reasonable language model
performance due to outlier values in blocks. To address the outliers with BFPs,
we propose MX+, a cost-effective and non-intrusive extension designed for
seamless integration into the microscaling (MX) formats. MX+ builds on the key
insight that the outlier does not need to use its exponent field in the element
data type, which allows us to repurpose the exponent field as an extended
mantissa to increase the precision of the outlier element. Our evaluation shows
that MX+ achieves significantly higher model performance compared to the 4-bit
MX format (MXFP4) with negligible storage overhead and slowdown, thus offering
a compelling alternative to MXFP4 or MXFP6 for efficient LLM inference.

## Directory Structure
- `lm_eval`: [lm-evaluation-harness library](https://github.com/EleutherAI/lm-evaluation-harness/tree/1736d78dd9615107e68ec7f74043b02d4ab68d12)
- `microxcaling`: [Microsoft MX PyTorch emulation library](https://github.com/microsoft/microxcaling/tree/947417195c5dd44fe7787df92fd29549c54175e1) 
- `scripts`: scripts for perplexity and accuracy evaluation
    - `image-classification`: scripts for accuracy evaluation of CNN and Vision Transformer models
- `figures`: assets

## Getting Started

Set CUDA-related environment variables.
```
export CUDA_PATH=/tools/cuda/cuda12.2
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:$LD_LIBRARY_PATH
export CC=/usr/bin/gcc-11
export CXX=/usr/bin/g++-11
export HF_TOKEN=your_hf_token
```

### Setup 

```sh
git clone https://github.com/snu-comparch/MX-Plus.git --recursive
conda create -n mx-plus python=3.9
conda activate mx-plus

cd MX-Plus
pip install cmake numpy==1.26.1 pyarrow==14.0.1
pip install -r requirements.txt
pip install flash_attn==2.7.4.post1 --no-build-isolation

cd microxcaling
cp ../mx-plus.patch . && git apply mx-plus.patch
pip install --no-build-isolation -e .

cd ../lm_eval
cp ../lm-eval.patch . && git apply lm-eval.patch
pip install -e .
```

### Models

The evaluation scripts use the following Hugging Face models. They are
downloaded from the Hub on first use, so no manual download is required.

| Model | Hugging Face ID |
|---|---|
| OPT-66B | `facebook/opt-66b` |
| Llama-3.1-8B | `meta-llama/Meta-Llama-3.1-8B` |
| Llama-3.1-70B | `meta-llama/Meta-Llama-3.1-70B` |
| Mistral-7B | `mistralai/Mistral-7B-v0.3` |
| Phi-4 | `microsoft/phi-4` |
| Qwen2.5-14B | `Qwen/Qwen2.5-14B-Instruct` |

To use local copies instead, set the variables below (optional).
`OPT_BASE_PATH` and `LLAMA3_BASE_PATH` are prefixes: the scripts append the
model size (`-66b`, `-8B`, `-70B`). The other three are full model paths.

```sh
export OPT_BASE_PATH=/local/models/opt                # scripts append -66b
export LLAMA3_BASE_PATH=/local/models/Meta-Llama-3.1  # scripts append -8B and -70B
export MISTRAL_BASE_PATH=/local/models/Mistral-7B-v0.3
export PHI4_BASE_PATH=/local/models/phi-4
export QWEN2_BASE_PATH=/local/models/Qwen2.5-14B-Instruct
```

## Evaluation
We provide the scripts to reproduce accuracy and perplexity results in the `scripts` directory.
For example, the following command reproduces Tables 2 and 3 in the paper:
```sh
export TOKENIZERS_PARALLELISM=false
cd scripts 
bash lm_eval.sh # Table 2
bash base_ppl.sh && bash mx_ppl.sh && bash mx_plus_ppl.sh  # Table 3
```

We use `A100-SXM4-80GB GPU` for the evaluation.


## Citation

```bibtex
@inproceedings{lee-micro25,
  title = {MX+: Pushing the Limits of Microscaling Formats for Efficient Large Language Model Serving},
  author = {Lee, Jungi and Park, Junyong and Cha, Soohyun and Cho, Jaehoon and Sim, Jaewoong},
  booktitle = {Proceedings of the 58th IEEE/ACM International Symposium on Microarchitecture (MICRO)},
  year = {2025},
}
```
