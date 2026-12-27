import json
from types import SimpleNamespace

import pytest
import torch

from moe_pruning.data import document_chunks, prepare_data, split_for_hash, text_hash
from moe_pruning.runtime import evaluate


def test_document_boundaries_and_token_mask():
    tokenizer = SimpleNamespace(bos_token_id=1, eos_token_id=2)
    rows = list(document_chunks(list(range(10, 19)), tokenizer, sequence_length=6))
    assert [len(tokens) for tokens, mask in rows] == [5, 5, 3]
    assert sum(sum(mask) for tokens, mask in rows) == 9
    assert all(tokens[0] == 1 and not mask[0] for tokens, mask in rows)
    assert rows[-1][0][-1] == 2 and not rows[-1][1][-1]
    assert text_hash(" a\n b ") == text_hash("a b")


def test_prepare_quotas_dedup_and_nested_samples(monkeypatch, tmp_path):
    class Tokenizer:
        name_or_path, bos_token_id, eos_token_id = "test", 1, 2

        def __call__(self, text, **kwargs):
            return {"input_ids": list(range(10, 10 + len(text)))}

    class Dataset(list):
        def shuffle(self, **kwargs):
            return self

    data = Dataset({"text": f"document {i}"} for i in range(200))
    monkeypatch.setattr("datasets.load_dataset", lambda *a, **k: data)
    source = {"path": "test", "domain": "web", "revision": "a" * 40,
              "calibration_tokens": 30, "eval_tokens": 20}
    prepare_data(Tokenizer(), [source], tmp_path / "small", sequence_length=8)
    prepare_data(Tokenizer(), [{**source, "calibration_tokens": 60}], tmp_path / "large", sequence_length=8)
    manifests = [json.loads((tmp_path / size / "manifest.json").read_text()) for size in ("small", "large")]
    for manifest, quota in zip(manifests, (30, 60)):
        docs = manifest["documents"]
        assert sum(d["tokens"] for d in docs if d["split"] == "calibration") == quota
        assert sum(d["tokens"] for d in docs if d["split"] == "eval") == 20
        assert len({d["hash"] for d in docs}) == len(docs)
        assert all(split_for_hash(d["hash"]) == d["split"] for d in docs)
    tokens = []
    for size in ("small", "large"):
        rows = [json.loads(line) for line in (tmp_path / size / "calibration.jsonl").read_text().splitlines()]
        tokens.append([token for row in rows for token, mask in zip(row["input_ids"], row["text_mask"]) if mask])
    assert tokens[0] == tokens[1][:30]
    prepare_data(Tokenizer(), [{**source, "max_document_tokens": 3}], tmp_path / "capped")
    docs = json.loads((tmp_path / "capped" / "manifest.json").read_text())["documents"]
    assert max(d["tokens"] for d in docs) <= 3
    assert sum(d["tokens"] for d in docs if d["split"] == "calibration") == 30
    assert sum(d["tokens"] for d in docs if d["split"] == "eval") == 20


def test_evaluate_counts_targets_not_sequences(olmoe, batches):
    short = {**batches[0], "input_ids": batches[0]["input_ids"][:, :3],
             "attention_mask": torch.ones(1, 3, dtype=torch.long),
             "text_mask": torch.tensor([[False, True, True]]), "domain": "math"}
    a, b = evaluate(olmoe, batches), evaluate(olmoe, [short])
    combined = evaluate(olmoe, batches + [short])
    assert combined["tokens"] == 6
    assert combined["nll"] == pytest.approx((a["nll"] * 4 + b["nll"] * 2) / 6)


def test_hook_cleanup_on_failure(olmoe, batches):
    from moe_pruning.adapters import moe_layers
    from moe_pruning.runtime import collect
    bad = {**batches[0], "text_mask": torch.ones(1, 2, dtype=torch.bool)}
    with pytest.raises(RuntimeError):
        collect(olmoe, [bad])
    assert all(not layer.block._forward_hooks and not layer.input_norm._forward_pre_hooks
               for layer in moe_layers(olmoe))


def test_subset_preserves_domain_prefixes(tmp_path):
    from moe_pruning.data import calibration_subset
    rows = [{"domain": domain, "input_ids": [1, 10 + i, 20 + i, 2],
             "text_mask": [False, True, True, False], "document_hash": str(i)}
            for i, domain in enumerate(["web", "math", "web", "math"])]
    source, target = tmp_path / "full.jsonl", tmp_path / "pilot.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    calibration_subset(source, target, {"web": 3, "math": 1})
    actual = [json.loads(line) for line in target.read_text().splitlines()]
    assert sum(sum(row["text_mask"]) for row in actual) == 4
    for domain, count in {"web": 3, "math": 1}.items():
        def tokens(items):
            return [token for row in items if row["domain"] == domain
                    for token, mask in zip(row["input_ids"], row["text_mask"]) if mask]
        assert tokens(actual) == tokens(rows)[:count]
