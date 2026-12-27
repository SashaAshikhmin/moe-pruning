import argparse
import json
from pathlib import Path
import sys

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moe_pruning.cli import main
from moe_pruning.adapters import moe_layers


def run(output, kind):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    common = dict(vocab_size=41, hidden_size=16, intermediate_size=24,
                  num_attention_heads=4, num_key_value_heads=2, num_experts=6,
                  num_experts_per_tok=2, pad_token_id=0, eos_token_id=2, bos_token_id=1,
                  max_position_embeddings=64)
    if kind == "olmoe":
        config = transformers.OlmoeConfig(**common, num_hidden_layers=2, norm_topk_prob=False)
        model = transformers.OlmoeForCausalLM(config)
    else:
        config = transformers.Lfm2MoeConfig(**common, num_hidden_layers=3, num_dense_layers=1,
                                           moe_intermediate_size=12,
                                           layer_types=["conv", "full_attention", "conv"])
        model = transformers.Lfm2MoeForCausalLM(config)
    model.save_pretrained(output / "original")
    data = output / "tokens.jsonl"
    with data.open("x") as stream:
        for i in range(4):
            ids = [1] + torch.randint(3, 41, (12,)).tolist() + [2]
            stream.write(json.dumps({"input_ids": ids, "text_mask": [False] + [True] * 12 + [False],
                                     "domain": "web" if i < 2 else "math"}) + "\n")
    original, stats = str(output / "original"), str(output / "scores.json")
    main(["collect", "--model", original, "--data", str(data), "--chunk-size", "4", "--output", stats])
    main(["evaluate", "--model", original, "--data", str(data), "--output", str(output / "baseline.json")])
    for method in ("abs", "layer", "token", "frequency", "reap", "hope"):
        recipe = str(output / f"{method}.recipe.json")
        checkpoint = str(output / method)
        main(["select", "--scores", stats, "--method", method, "--fraction", "0.5", "--output", recipe])
        main(["prune", "--model", original, "--recipe", recipe, "--output", checkpoint])
        main(["evaluate", "--model", checkpoint, "--data", str(data), "--output", str(output / f"{method}.eval.json")])
    candidates = output / "candidates.json"
    candidates.write_text(json.dumps([[layer.index, 0] for layer in moe_layers(model)]))
    main(["single", "--model", original, "--data", str(data), "--scores", stats,
          "--candidates", str(candidates), "--output", str(output / "single.json")])
    print(f"CPU pipeline passed: {kind}, {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-type", choices=("olmoe", "lfm2_moe"), default="olmoe")
    args = parser.parse_args()
    run(args.output, args.model_type)
