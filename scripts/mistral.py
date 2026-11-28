import time
import argparse
from datautils import *
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

from mx import add_mx_args, get_mx_specs, mx_mapping
from transformers import MistralForCausalLM
import os

def get_mistral(model, seq_len, skip_attn_quant, model_dtype, mx_specs=None):
    mx_mapping.inject_pyt_ops(mx_specs)

    def skip(*args, **kwargs):
        pass

    torch.nn.init.kaiming_uniform_ = skip
    torch.nn.init.uniform_ = skip
    torch.nn.init.normal_ = skip
    if model_dtype == 'fp32':
        dtype = torch.float32
    else:
        dtype = torch.bfloat16
    if skip_attn_quant:
        model = MistralForCausalLM.from_pretrained(model, torch_dtype=dtype, device_map='auto', _attn_implementation="flash_attention_2")
    else:
        model = MistralForCausalLM.from_pretrained(model, torch_dtype=dtype, device_map='auto', _attn_implementation="eager")
    model.seqlen = seq_len
    return model

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=str, help='Mistral model to load')
    parser.add_argument('--eval_dataset', type=str, choices=['wikitext2', 'c4'])
    parser.add_argument('--seed', type=int, default=0, help='Seed for sampling the calibration data.')
    parser.add_argument('--seq_len', type=int, default=2048, help='sequence length of the model')
    parser.add_argument('--eval_samples', type=int, default=0, help='number of evaluation samples')
    parser.add_argument('--base', action='store_true')
    parser.add_argument('--model_dtype', type=str, default='bf16', choices=['fp32', 'bf16'])
    parser.add_argument('--skip_lm_head_quant', action='store_true')
    parser.add_argument('--skip_attn_quant', action='store_true')
    parser = add_mx_args(parser)
    args = parser.parse_args()

    mx_specs = get_mx_specs(args)
    if args.base:
        mx_specs=None

    model = get_mistral(args.model, args.seq_len, args.skip_attn_quant, args.model_dtype, mx_specs)
    model.eval()

    dataset = args.eval_dataset
    testloader = get_loaders(
        dataset, args.seed, seqlen=model.seqlen, model=args.model
    )

    dev = torch.device('cuda:0')
    testloader = testloader.input_ids
    model = model.to(dev)
    if args.eval_samples:
        nsamples = args.eval_samples 
    else:
        nsamples = min(1000, testloader.numel() // model.seqlen)

    testloader = testloader.to(dev)
    nlls = []
    nan_count=0
    dtype = next(iter(model.parameters())).dtype
    outs = torch.zeros((nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device = dev)

    with torch.no_grad():
        for i in tqdm(range(nsamples)):
            batch = testloader[:, (i * model.seqlen):((i + 1) * model.seqlen)].to(dev)
            outs[i] = model.model(batch).last_hidden_state

    with torch.no_grad():
        for i in range(nsamples):
            hidden_states = outs[i].unsqueeze(0)
            if args.skip_lm_head_quant:
                lm_weights = model.lm_head.weight
                lm_logits = torch.einsum('bni,oi->bno', hidden_states, lm_weights)
            else:
                lm_logits = model.lm_head(hidden_states)

            shift_logits = lm_logits[:, :-1, :].contiguous()
            shift_labels = testloader[:, (i * model.seqlen):((i + 1) * model.seqlen)][:, 1:]
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            neg_log_likelihood = loss.float() * model.seqlen
            nlls.append(neg_log_likelihood)
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))
    print("Perplexity: ", ppl.item())
