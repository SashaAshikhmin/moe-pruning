import argparse
import copy
import json
import time
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moe_pruning.adapters import moe_layers, prune_model
from moe_pruning.runtime import collect, evaluate, load_model, save_hf_model


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    start = time.monotonic()
    model = load_model(args.model, 'cuda', torch.bfloat16)
    torch.cuda.synchronize()
    report = {'load_seconds': time.monotonic() - start, 'layers': []}
    text = ('A scientific experiment compares a prediction with observations. '
            'We measure changes in language model predictions after removing an expert. ') * 40
    ids = tokenizer(text, return_tensors='pt', truncation=True, max_length=256).input_ids.cuda()
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[:, 0] = False
    batch = {'input_ids': ids, 'attention_mask': torch.ones_like(ids), 'text_mask': mask, 'domain': 'smoke'}
    inputs = {}
    handles = []
    for layer in moe_layers(model):
        def capture(module, values, index=layer.index):
            inputs[index] = values[0].detach()[:, :32].contiguous()
        handles.append(layer.block.register_forward_pre_hook(capture))
    try:
        baseline_logits = model(input_ids=ids, use_cache=False).logits
    finally:
        for handle in handles:
            handle.remove()
    for layer in moe_layers(model):
        x = inputs[layer.index]
        native = layer.block(x)
        native = native[0] if isinstance(native, tuple) else native
        replay = layer.replay(x.flatten(0, 1)).reshape_as(native)
        torch.testing.assert_close(replay, native, rtol=0.03, atol=0.003)
        row = {'layer': layer.index, 'native_max_abs': (native.float() - replay.float()).abs().max().item()}
        _, selected = layer.route(x.flatten(0, 1))
        candidates = [int(selected[0, 0]), next(i for i in range(layer.num_experts) if i not in selected[0].tolist())]
        row['deletions'] = []
        for expert in candidates:
            keep = [i for i in range(layer.num_experts) if i != expert]
            expected = layer.replay(x.flatten(0, 1), keep).reshape_as(native)
            changed = copy.copy(layer)
            changed.block = copy.deepcopy(layer.block)
            changed.prune(keep)
            actual = changed.block(x)
            actual = actual[0] if isinstance(actual, tuple) else actual
            torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.003)
            row['deletions'].append({'expert': expert, 'max_abs': (actual.float() - expected.float()).abs().max().item()})
            del changed
        report['layers'].append(row)
        print(f"Validated layer {layer.index}", flush=True)
    torch.cuda.synchronize()
    start = time.monotonic()
    report['calibration'] = collect(model, [batch], chunk_size=128)
    torch.cuda.synchronize()
    report['collect_wall_seconds'] = time.monotonic() - start
    report['baseline'] = evaluate(model, [batch])
    prune_model(model, {str(layer.index): list(range(24)) for layer in moe_layers(model)})
    expected_logits = model(input_ids=ids, use_cache=False).logits
    path = args.output / 'hf-25pct-check'
    save_hf_model(model, path, tokenizer)
    del model, baseline_logits
    torch.cuda.empty_cache()
    restored = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                device_map={'': 'cuda'}, attn_implementation='eager', experts_implementation='eager').eval()
    actual_logits = restored(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(actual_logits, expected_logits, rtol=0.01, atol=0.01)
    report['hf_roundtrip_max_abs'] = (actual_logits.float() - expected_logits.float()).abs().max().item()
    report['pruned'] = evaluate(restored, [batch])
    report['peak_cuda_bytes'] = torch.cuda.max_memory_allocated()
    (args.output / 'gpu-check.json').write_text(json.dumps(report, indent=2) + '\n')
    print('GPU correctness and standard HF roundtrip passed', flush=True)


if __name__ == '__main__':
    main()
