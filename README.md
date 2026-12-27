# Expert pruning with rerouting

This project studies how to remove routed experts from mixture-of-experts language models without fine-tuning. The scoring pass estimates how much a block's output changes when one expert is removed and the remaining experts are routed again. The pruning pass physically slices the expert and router weights while preserving the original top-k.

The main experiment uses [LFM2.5-8B-A1B-Base](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-Base). The implementation includes adapters for LFM2 MoE and OLMoE. The archived quality results cover LFM.

## Results

The unpruned model has a next-token cross-entropy (CE) of **2.497160** on the 250,000-token development set. Lower CE is better.

| Selection | CE at 25% expert removal | CE at 50% expert removal |
| --- | ---: | ---: |
| Absolute perturbation, uniform quotas | 2.713815 | 3.124369 |
| Token-normalized perturbation, uniform quotas | 2.765127 | 3.126377 |
| Routing frequency, uniform quotas | 2.815707 | 3.646122 |
| REAP adaptation, uniform quotas | 2.741503 | 3.243247 |
| HOPE adaptation, uniform quotas | 2.739173 | 3.193531 |
| Layer-normalized perturbation, global budget | **2.671457** | 3.134900 |
| Token-normalized perturbation, global budget | 2.740311 | 3.120079 |
| Token-normalized perturbation with recalibration, uniform quotas | — | **3.099090** |

Removing 25% or 50% of the routed experts removes 22.89% or 45.78% of all model parameters, respectively. All variants retain top-4 routing. The selected global variant also beats the matched-quota adaptations of REAP and HOPE in aggregate dev CE at 25%. Results are from one model and one seed. The same development set was used to select the quota controls. At 50%, the best aggregate result still loses to uniform REAP on the math and science slices.

The [results directory](results/) contains the complete 24-point dev comparison, per-domain scores, expert indices, calibration statistics, [benchmark results](results/benchmarks.md), and original run metadata with machine-specific paths removed. Historical code hashes describe the code used for those runs. [REAP](https://arxiv.org/abs/2510.13999) uses LFM's native router weights here. [HOPE](https://arxiv.org/abs/2609.18916) uses a scaled objective for SLSQP.

## Installation

Use Python 3.11 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
moe-prune --help
python -m pytest -q
python scripts/cpu_smoke.py --model-type lfm2_moe --output runs/cpu-smoke-lfm
```

The smoke script initializes a tiny random model and needs no GPU or model download. The package defaults to `.cache/moe-pruning` under the current directory. Set `MOE_PRUNING_CACHE` to choose another location.

The historical LFM runs used one NVIDIA A100, BF16, eager attention and experts, Transformers 5.9.0, and a vendor build of PyTorch 2.8. The local package depends on PyTorch 2.9 or newer. See the run metadata for the recorded versions.

## Reproduce the LFM dev experiments

The [dataset configuration](configs/lfm-data.json) pins three Hugging Face dataset revisions. The mixture is 70% FineWeb, 15% OpenWebMath, and 15% filtered arXiv papers by text tokens. Preparation streams documents with a fixed seed, drops exact duplicates after whitespace normalization, and splits by normalized document hash. It caps each document at 512 text tokens and masks BOS and EOS for scoring. The dev set contains 250,000 text tokens and 685 documents. Calibration contains 1,000,000 tokens and 2,619 documents. The [validation record](results/data-validation.json) includes counts and SHA-256 digests.

```bash
MODEL_ID=LiquidAI/LFM2.5-8B-A1B-Base
REVISION=6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8
MODEL=models/LFM2.5-8B-A1B-Base
DATA=data/lfm
UNIFORM=runs/lfm-uniform

hf download "$MODEL_ID" --revision "$REVISION" --local-dir "$MODEL"
moe-prune prepare --model "$MODEL_ID" --revision "$REVISION" \
  --sources configs/lfm-data.json --output "$DATA" \
  --seed 42 --sequence-length 514 --buffer-size 1000

python scripts/lfm_pilot.py --model "$MODEL" --source configs/lfm-source.json \
  --calibration "$DATA/calibration.jsonl" --dev "$DATA/eval.jsonl" \
  --output "$UNIFORM" --report "$UNIFORM/summary.md"

python scripts/lfm_ablation.py --model "$MODEL" \
  --calibration "$DATA/calibration.jsonl" --dev "$DATA/eval.jsonl" \
  --previous "$UNIFORM" --output runs/lfm-ablation
```

Check the prepared JSONL hashes against [data-validation.json](results/data-validation.json) when reproducing the archived experiment. The uniform run saves standard Hugging Face checkpoints and can use substantial disk space. The ablation accepts `--previous results/uniform` to reuse archived scores and baseline metrics. It checks the input data and model configuration hashes before evaluation and saves recipes and scores. The general CLI provides `prepare`, `collect`, `select`, `prune`, `evaluate`, `subset`, and `single`.

To restore an archived recipe after downloading the exact base checkpoint, pass its `keep` map to `prune_model`. Unequal quotas use the project's checkpoint loader:

```python
import json
from pathlib import Path

import torch

from moe_pruning.adapters import prune_model
from moe_pruning.runtime import load_model, save_model

recipe = json.loads(Path("results/ablation/global-layer-25.json").read_text())
model = load_model("models/LFM2.5-8B-A1B-Base", dtype=torch.bfloat16)
prune_model(model, recipe["keep"])
save_model(model, "runs/restored-global-layer-25")
```

The [benchmark config](configs/lfm-benchmarks.json) lists the four fully evaluated tasks and their few-shot settings. Run `python scripts/lfm_autometrics.py --config configs/lfm-benchmarks.json` after exporting the uniform checkpoints and installing a compatible `lm_eval` environment. The original run used a customized lm-evaluation-harness 0.4.9.1. It used the HF backend and a Transformers 5.9 import compatibility patch. Exact scores may depend on that harness and its datasets.
