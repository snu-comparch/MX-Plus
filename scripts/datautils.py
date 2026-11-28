import numpy as np
import random
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, LlamaTokenizer

def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)

def get_wikitext2(seqlen, model):
    testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')

    try:
        tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False)
    except:
        tokenizer = LlamaTokenizer.from_pretrained(model, use_fast=False)
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

    return testenc

def get_c4(seqlen, model):
    valdata = load_dataset(
        'allenai/c4', data_files={'validation':'en/c4-validation.00000-of-00008.json.gz'}, split='validation', use_auth_token=False
    )

    try:
        tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False)
    except:
        tokenizer = LlamaTokenizer.from_pretrained(model, use_fast=False)

    valenc = []
    count = 0
    i = 0

    for _ in range(len(valdata)):
        while True:
            tmp = tokenizer(valdata[i]['text'], return_tensors='pt')
            if tmp.input_ids.shape[1] >= seqlen:
                break
            if (i == len(valdata) - 1):
                break
            i += 1
        if (i == len(valdata) - 1) and tmp.input_ids.shape[1] < seqlen:
            break
        if (tmp.input_ids.shape[1] == seqlen):
            k = 0
        else:
            k = random.randint(0, tmp.input_ids.shape[1] - seqlen - 1)
        j = k + seqlen
        valenc.append(tmp.input_ids[:, k:j])
        if (i == len(valdata) - 1):
            break
        i += 1
    valenc = torch.hstack(valenc)
    class TokenizerWrapper:
        def __init__(self, input_ids):
            self.input_ids = input_ids
    valenc = TokenizerWrapper(valenc)

    return valenc


def get_loaders(
    name, seed=0, seqlen=2048, model=''
):
    random.seed(seed)
    if 'wikitext2' in name:
        return get_wikitext2(seqlen, model)
    elif 'c4' in name:
        return get_c4(seqlen, model)
    else:
        NotImplementedError
