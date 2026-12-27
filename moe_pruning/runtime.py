import json
import copy
import math
import os
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .adapters import moe_layers, prune_model
from .scores import LayerStats

CACHE_ROOT = Path(os.environ.get("MOE_PRUNING_CACHE", ".cache/moe-pruning")).expanduser()


def load_model(path, device="cpu", dtype=torch.float32, revision=None):
    from accelerate import init_empty_weights, load_checkpoint_and_dispatch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(path, revision=revision, cache_dir=CACHE_ROOT / "hub")
    recipe = getattr(config, "expert_keep_indices", None)
    if recipe:
        if not Path(path).is_dir():
            raise ValueError("Custom pruned checkpoints must be local")
        del config.expert_keep_indices
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(config, torch_dtype=dtype,
                                                    attn_implementation="eager")
            prune_model(model, recipe)
        model.tie_weights()
        model = load_checkpoint_and_dispatch(model, path, device_map={"": device}, dtype=dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            path, revision=revision, torch_dtype=dtype, attn_implementation="eager",
            device_map={"": device}, cache_dir=CACHE_ROOT / "hub")
    if hasattr(model, "set_experts_implementation"):
        model.set_experts_implementation("eager")
    return model.eval()


def save_model(model, path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}")
    model.save_pretrained(path, safe_serialization=True, max_shard_size="4GB", save_original_format=False)


def save_hf_model(model, path, tokenizer=None):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}")
    counts = {layer.num_experts for layer in moe_layers(model)}
    if len(counts) != 1:
        raise ValueError("Standard HF export requires equal expert counts per layer")
    original_config = model.config
    model.config = copy.deepcopy(original_config)
    model.config.num_experts = counts.pop()
    if hasattr(model.config, "expert_keep_indices"):
        del model.config.expert_keep_indices
    try:
        model.save_pretrained(path, safe_serialization=True, max_shard_size="4GB", save_original_format=True)
        if tokenizer is not None:
            tokenizer.save_pretrained(path)
        recipe = getattr(original_config, "expert_keep_indices", {})
        (path / "expert_map.json").write_text(json.dumps(recipe, indent=2) + "\n")
    finally:
        model.config = original_config


def read_batches(path, device="cpu", limit=None):
    with open(path) as stream:
        for index, line in enumerate(stream):
            if limit is not None and index >= limit:
                break
            row = json.loads(line)
            ids = torch.tensor([row["input_ids"]], dtype=torch.long, device=device)
            if ids.shape[1] < 2:
                raise ValueError("A sequence needs at least two tokens")
            mask = torch.tensor([row.get("text_mask", [1] * ids.shape[1])],
                                dtype=torch.bool, device=device)
            if mask.shape != ids.shape:
                raise ValueError("text_mask length differs from input_ids")
            yield {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                   "text_mask": mask, "domain": row.get("domain", "unknown")}


@torch.no_grad()
def evaluate(model, batches, logits_chunk=128):
    model.eval()
    totals = {}
    start = time.monotonic()
    for batch in batches:
        ids = batch["input_ids"]
        attention = batch["attention_mask"].bool()
        mask = batch.get("text_mask", attention)[:, 1:] & attention[:, 1:] & attention[:, :-1]
        logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits
        loss_sum, count = 0.0, 0
        for offset in range(0, ids.shape[1] - 1, logits_chunk):
            end = min(offset + logits_chunk, ids.shape[1] - 1)
            selected = mask[:, offset:end]
            if not selected.any():
                continue
            prediction = logits[:, offset:end][selected].float()
            target = ids[:, offset + 1:end + 1][selected]
            loss_sum += F.cross_entropy(prediction, target, reduction="sum").item()
            count += target.numel()
        domain = batch.get("domain", "unknown")
        row = totals.setdefault(domain, [0.0, 0])
        row[0] += loss_sum
        row[1] += count
    total_loss = sum(row[0] for row in totals.values())
    total_count = sum(row[1] for row in totals.values())
    if not total_count:
        raise ValueError("No valid next-token targets")

    def report(loss, count):
        nll = loss / count
        return {"nll": nll, "ppl": math.exp(nll) if nll < 700 else None, "tokens": count}

    return {**report(total_loss, total_count), "seconds": time.monotonic() - start,
            "domains": {key: report(*row) for key, row in totals.items() if row[1]}}


@torch.no_grad()
def collect(model, batches, chunk_size=128):
    model.eval()
    layers = moe_layers(model)
    stats = {str(layer.index): LayerStats(layer, chunk_size) for layer in layers}
    handles, residuals, verified = [], {}, set()
    context = {}

    def capture_h(key):
        def hook(module, args):
            residuals[key] = args[0].detach()
        return hook

    def observe(layer):
        key = str(layer.index)

        def hook(module, args, output):
            x = args[0].detach()
            if key not in verified:
                reference = output[0] if isinstance(output, tuple) else output
                sample = x.reshape(-1, x.shape[-1])[:chunk_size]
                actual = layer.replay(sample)
                expected = reference.reshape(-1, x.shape[-1])[:chunk_size]
                tolerance = 3e-2 if x.dtype in (torch.float16, torch.bfloat16) else 2e-5
                torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance * 0.01)
                verified.add(key)
            stats[key].update(x, residuals.pop(key), context["mask"])
        return hook

    start = time.monotonic()
    if next(model.parameters()).is_cuda:
        torch.cuda.reset_peak_memory_stats()
    try:
        for layer in layers:
            handles.append(layer.input_norm.register_forward_pre_hook(capture_h(str(layer.index))))
            handles.append(layer.block.register_forward_hook(observe(layer)))
        for batch_index, batch in enumerate(batches, 1):
            if batch_index == 1 or batch_index % 8 == 0:
                tokens = next(iter(stats.values())).tokens
                print(f"Calibration batch {batch_index}: {tokens} scored tokens, {time.monotonic() - start:.1f}s", flush=True)
            context["mask"] = batch["attention_mask"].bool() & batch.get("text_mask", batch["attention_mask"]).bool()
            model.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return {"layers": {key: value.result() for key, value in stats.items()},
            "seconds": time.monotonic() - start,
            "peak_cuda_bytes": torch.cuda.max_memory_allocated() if next(model.parameters()).is_cuda else 0,
            "verified_replay_layers": sorted(verified, key=int)}
