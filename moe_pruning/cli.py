import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import torch

from .adapters import moe_layers, prune_model
from .runtime import CACHE_ROOT, collect, evaluate, load_model, read_batches, save_model
from .scores import select_experts


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def provenance(args):
    result = {"arguments": vars(args), "versions": {name: importlib.metadata.version(name)
              for name in ("torch", "transformers", "accelerate", "datasets", "scipy")}}
    if getattr(args, "data", None):
        digest = hashlib.sha256()
        with open(args.data, "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        result["data_sha256"] = digest.hexdigest()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Exact-routing expert pruning")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("collect", "evaluate", "prune", "single"):
        command = commands.add_parser(name)
        command.add_argument("--model", required=True)
        command.add_argument("--revision")
        command.add_argument("--device", default="cpu")
        command.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32")
        command.add_argument("--output", required=True)
        if name == "prune":
            command.add_argument("--recipe", required=True)
        else:
            command.add_argument("--data", required=True)
            command.add_argument("--limit", type=int)
            if name == "collect":
                command.add_argument("--chunk-size", type=int, default=128)
            if name == "single":
                command.add_argument("--candidates", required=True)
                command.add_argument("--scores", required=True)
    select = commands.add_parser("select")
    select.add_argument("--scores", required=True)
    select.add_argument("--method", choices=("abs", "layer", "token", "frequency", "reap", "hope"), required=True)
    select.add_argument("--fraction", type=float, required=True)
    select.add_argument("--global-budget", action="store_true")
    select.add_argument("--min-experts", type=int)
    select.add_argument("--output", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--model", required=True)
    prepare.add_argument("--revision", required=True)
    prepare.add_argument("--sources", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--sequence-length", type=int, default=2048)
    prepare.add_argument("--buffer-size", type=int, default=10000)
    subset = commands.add_parser("subset")
    subset.add_argument("--data", required=True)
    subset.add_argument("--quotas", required=True, help="JSON file mapping domain names to token counts")
    subset.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "subset":
        from .data import calibration_subset
        calibration_subset(args.data, args.output, json.loads(Path(args.quotas).read_text()))
        write_json(args.output + ".manifest.json", provenance(args))
        return
    if args.command == "prepare":
        from transformers import AutoTokenizer
        from .data import prepare_data
        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, cache_dir=CACHE_ROOT / "hub")
        prepare_data(tokenizer, json.loads(Path(args.sources).read_text()), args.output,
                     args.seed, args.sequence_length, args.buffer_size)
        write_json(Path(args.output) / "run.json", provenance(args))
        return
    if args.command == "select":
        report = json.loads(Path(args.scores).read_text())
        keep = select_experts(report["layers"], args.method, args.fraction,
                              args.global_budget, args.min_experts)
        write_json(args.output, {"keep": keep, "source": report["source"],
                                  "provenance": provenance(args)})
        return
    torch.manual_seed(42)
    model = load_model(args.model, args.device, getattr(torch, args.dtype), args.revision)
    source = {"model": args.model, "revision": getattr(model.config, "_commit_hash", None) or args.revision,
              "model_type": model.config.model_type,
              "num_experts": {str(layer.index): layer.num_experts for layer in moe_layers(model)},
              "previous_keep": getattr(model.config, "expert_keep_indices", {})}
    if args.command == "single":
        from .experiments import rank_summary, single_deletions
        scores = json.loads(Path(args.scores).read_text())
        if scores["source"] != source:
            raise ValueError("Scores belong to a different checkpoint or revision")
        candidates = json.loads(Path(args.candidates).read_text())
        result = single_deletions(model, candidates, lambda: read_batches(args.data, args.device, args.limit))
        result["ranking"] = rank_summary(result["deletions"], scores["layers"])
        write_json(args.output, {**result, "source": source, "provenance": provenance(args)})
    elif args.command == "prune":
        recipe = json.loads(Path(args.recipe).read_text())
        if recipe["source"] != source:
            raise ValueError("Recipe belongs to a different checkpoint or revision")
        before = sum(p.numel() for p in model.parameters())
        prune_model(model, recipe["keep"])
        after = sum(p.numel() for p in model.parameters())
        save_model(model, args.output)
        write_json(Path(args.output) / "pruning.json", {"recipe": recipe, "parameters_before": before,
                   "parameters_after": after, "removed_parameter_fraction": 1 - after / before,
                   "provenance": provenance(args)})
    else:
        batches = read_batches(args.data, args.device, args.limit)
        result = collect(model, batches, args.chunk_size) if args.command == "collect" else evaluate(model, batches)
        write_json(args.output, {**result, "source": source, "provenance": provenance(args)})


if __name__ == "__main__":
    main()
