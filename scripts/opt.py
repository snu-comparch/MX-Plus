import time
import argparse
from datautils import *
from tqdm import tqdm

import torch
import torch.nn as nn
import numpy as np

from mx import add_mx_args, get_mx_specs, mx_mapping
from transformers import OPTForCausalLM
import os


def get_opt(model, seq_len, skip_attn_quant, model_dtype, mx_specs=None):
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
        model = OPTForCausalLM.from_pretrained(model, torch_dtype=dtype, device_map='cpu', _attn_implementation="flash_attention_2")
    else:
        model = OPTForCausalLM.from_pretrained(model, torch_dtype=dtype, device_map='cpu', _attn_implementation="eager")
    model.seqlen = seq_len
    return model

@torch.no_grad()
def opt_eval(model, testenc, dev, eval_sample, skip_lm_head_quant = False):
    testenc = testenc.input_ids
    if eval_sample:
        nsamples = eval_sample
    else:
        nsamples = min(1000, testenc.numel() // model.seqlen)
    print("nsamples: ", nsamples)

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.decoder.layers

    model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.to(dev)
    model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(dev)
    if hasattr(model.model.decoder, 'project_out') and model.model.decoder.project_out:
        model.model.decoder.project_out = model.model.decoder.project_out.to(dev) 
    if hasattr(model.model.decoder, 'project_in') and model.model.decoder.project_in:
        model.model.decoder.project_in = model.model.decoder.project_in.to(dev) 
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {'i': 0, 'attention_mask': None}

    class Catcher(nn.Module):

        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['attention_mask'] = kwargs['attention_mask']
            raise ValueError

    layers[0] = Catcher(layers[0])
    for i in range(nsamples):
        batch = testenc[:, (i * model.seqlen):((i + 1) * model.seqlen)].to(dev)
        try:
            model(batch)
        except ValueError:
            pass
    layers[0] = layers[0].module

    layers[0] = layers[0].cpu()
    model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.cpu()
    model.model.decoder.embed_positions = model.model.decoder.embed_positions.cpu()
    if hasattr(model.model.decoder, 'project_out') and model.model.decoder.project_out:
        model.model.decoder.project_out = model.model.decoder.project_out.cpu()
    if hasattr(model.model.decoder, 'project_in') and model.model.decoder.project_in:
        model.model.decoder.project_in = model.model.decoder.project_in.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    attention_mask = cache['attention_mask']

    for i in tqdm(range(len(layers))):
        layer = layers[i].to(dev)

        for j in range(nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps

    if model.model.decoder.final_layer_norm is not None:
        model.model.decoder.final_layer_norm = model.model.decoder.final_layer_norm.to(dev)
    if model.model.decoder.project_out is not None:
        model.model.decoder.project_out = model.model.decoder.project_out.to(dev)
    model.lm_head = model.lm_head.to(dev)

    testenc = testenc.to(dev)
    nlls = []
    for i in range(nsamples):
        hidden_states = inps[i].unsqueeze(0)
        if model.model.decoder.final_layer_norm is not None:
            hidden_states = model.model.decoder.final_layer_norm(hidden_states)
        if model.model.decoder.project_out is not None:
            hidden_states = model.model.decoder.project_out(hidden_states)
        if skip_lm_head_quant:
            lm_weights = model.lm_head.weight
            lm_logits = torch.einsum('bni,oi->bno', hidden_states, lm_weights)
        else:
            lm_logits = model.lm_head(hidden_states)
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = testenc[:, (i * model.seqlen):((i + 1) * model.seqlen)][:, 1:]
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        neg_log_likelihood = loss.float() * model.seqlen
        nlls.append(neg_log_likelihood)
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))
    print("Perplexity: ", ppl.item())

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=str, help='OPT model to load' )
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

    model = get_opt(args.model, args.seq_len, args.skip_attn_quant, args.model_dtype, mx_specs)
    model.eval()

    dataset = args.eval_dataset
    testloader = get_loaders(
        dataset, args.seed, model=args.model, seqlen=model.seqlen
    )

    opt_eval(model, testloader, 'cuda', args.eval_samples, args.skip_lm_head_quant)
