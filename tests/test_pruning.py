import copy

import pytest
import torch
from torch.nn import functional as F

from moe_pruning.adapters import moe_layers, prune_model
from moe_pruning.runtime import collect, evaluate, load_model, save_model
from moe_pruning.scores import LayerStats, select_experts, solve_hope


def block_output(layer, x):
    result = layer.block(x)
    return result[0] if isinstance(result, tuple) else result


@pytest.mark.parametrize("fixture", ["olmoe", "lfm"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_native_replay_and_physical_removal(request, fixture, dtype):
    model = request.getfixturevalue(fixture).to(dtype)
    layer = moe_layers(model)[0]
    x = torch.randn(2, 5, 16, dtype=dtype)
    native = layer.block(x)
    native = native[0] if isinstance(native, tuple) else native
    tolerance = 0.02 if dtype == torch.bfloat16 else 1e-6
    torch.testing.assert_close(layer.replay(x.flatten(0, 1)), native.flatten(0, 1), atol=tolerance, rtol=tolerance)
    for removed in range(layer.num_experts):
        keep = [i for i in range(layer.num_experts) if i != removed]
        expected = layer.replay(x.flatten(0, 1), keep)
        small = copy.deepcopy(layer)
        small.prune(keep)
        actual = small.block(x)
        actual = actual[0] if isinstance(actual, tuple) else actual
        torch.testing.assert_close(expected, actual.flatten(0, 1), atol=tolerance, rtol=tolerance)
        assert small.num_experts == 5


@torch.no_grad()
def test_unselected_expert_changes_olmoe(olmoe):
    layer = moe_layers(olmoe)[0]
    x = torch.randn(1, 16)
    _, selected = layer.route(x)
    removed = next(i for i in range(6) if i not in selected[0].tolist())
    keep = [i for i in range(6) if i != removed]
    assert not torch.allclose(layer.replay(x), layer.replay(x, keep), atol=1e-8)
    layer.router.norm_topk_prob = True
    torch.testing.assert_close(layer.replay(x), layer.replay(x, keep), atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize("fixture", ["olmoe", "lfm"])
@torch.no_grad()
def test_unequal_quotas_roundtrip(request, fixture, tmp_path, batches):
    model = request.getfixturevalue(fixture)
    layers = moe_layers(model)
    before = sum(p.numel() for p in model.parameters())
    keep = {str(layers[0].index): [0, 2, 4], str(layers[1].index): [1, 2, 3, 5]}
    prune_model(model, keep)
    expected = model(input_ids=batches[0]["input_ids"], use_cache=False).logits
    assert sum(p.numel() for p in model.parameters()) < before
    save_model(model, tmp_path / "model")
    restored = load_model(tmp_path / "model")
    actual = restored(input_ids=batches[0]["input_ids"], use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert [layer.num_experts for layer in moe_layers(restored)] == [3, 4]
    key = str(layers[0].index)
    prune_model(restored, {key: [0, 2]})
    assert restored.config.expert_keep_indices[key] == [0, 4]


@torch.no_grad()
def test_scores_against_physical_counterfactuals(olmoe):
    layer = moe_layers(olmoe)[0]
    x = torch.randn(1, 7, 16)
    h = torch.randn_like(x) * torch.arange(1, 8).view(1, 7, 1)
    mask = torch.tensor([[True, True, False, True, True, False, True]])
    stats = LayerStats(layer, chunk_size=2)
    stats.update(x, h, mask)
    result = stats.result()
    original = block_output(layer, x)
    for expert in range(6):
        changed = copy.deepcopy(layer)
        changed.prune([i for i in range(6) if i != expert])
        delta = (original - block_output(changed, x)).float().norm(dim=-1)[mask]
        norm = h.float().norm(dim=-1)[mask]
        assert result["abs"][expert] == pytest.approx(delta.mean().item(), abs=1e-7)
        assert result["token"][expert] == pytest.approx((delta / (norm + 1e-6)).mean().item(), abs=1e-7)
    assert result["tokens"] == 5
    assert sum(result["frequency"]) == 5 * layer.top_k
    assert 15 <= result["expert_token_evaluations"] <= 30
    assert select_experts({"0": result}, "abs", 0.5) == select_experts({"0": result}, "layer", 0.5)


@pytest.mark.parametrize("fixture", ["olmoe", "lfm"])
def test_collection_and_ce(request, fixture, batches):
    model = request.getfixturevalue(fixture)
    report = collect(model, batches, chunk_size=2)
    assert len(report["verified_replay_layers"]) == 2
    assert all(row["tokens"] == 4 for row in report["layers"].values())
    assert all(not layer.block._forward_hooks for layer in moe_layers(model))
    result = evaluate(model, batches, logits_chunk=2)
    with torch.no_grad():
        logits = model(input_ids=batches[0]["input_ids"], use_cache=False).logits
        expected = F.cross_entropy(logits[0, :4], batches[0]["input_ids"][0, 1:5]).item()
    assert result["tokens"] == 4
    assert result["nll"] == pytest.approx(expected, abs=1e-6)


def test_selection_limits_and_ties():
    scores = {str(i): {"num_experts": 6, "top_k": 2, "token": [0.] * 6} for i in range(2)}
    keep = select_experts(scores, "token", 0.5, global_budget=True, min_experts=3)
    assert keep == {"0": [3, 4, 5], "1": [3, 4, 5]}
    with pytest.raises(ValueError, match="infeasible"):
        select_experts(scores, "token", 0.9)
    with pytest.raises(ValueError, match="infeasible"):
        select_experts(scores, "token", 0.9, global_budget=True)
    assert solve_hope([[1., 0.], [0., 4.]], 1) == [0]
    assert solve_hope([[1e8, 0.], [0., 4e8]], 1) == [0]
    assert solve_hope([[1e-8, 0.], [0., 4e-8]], 1) == [0]


def test_invalid_pruning_is_not_partial(olmoe):
    with pytest.raises(ValueError):
        prune_model(olmoe, {"0": [0, 1, 2], "1": [0]})
    assert all(layer.num_experts == 6 for layer in moe_layers(olmoe))


def test_single_deletions_restore_model(olmoe, batches):
    from moe_pruning.experiments import rank_summary, single_deletions
    before = {name: value.clone() for name, value in olmoe.state_dict().items()}
    result = single_deletions(olmoe, [(0, 0), (1, 2)], lambda: iter(batches))
    assert len(result["deletions"]) == 2
    for name, value in olmoe.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    stats = collect(olmoe, batches)["layers"]
    ranking = rank_summary(result["deletions"], stats)
    assert ranking["pooled"]["token"]["candidates"] == 2
    assert ranking["pooled"]["token"]["spearman"] is None


@pytest.mark.parametrize("fixture", ["olmoe", "lfm"])
@torch.no_grad()
def test_sparse_candidates_with_ties(request, fixture):
    layer = moe_layers(request.getfixturevalue(fixture))[0]
    layer.block.gate.weight.zero_()
    if hasattr(layer.block, "expert_bias"):
        layer.block.expert_bias.zero_()
    x = torch.randn(9, 16)
    dense = layer.all_experts(x)
    sparse, routes, evaluations = layer.candidate_outputs(x)
    for weights, selected in routes:
        torch.testing.assert_close(layer.combine(sparse, weights, selected),
                                   layer.combine(dense, weights, selected))
    assert evaluations <= 9 * layer.num_experts


@pytest.mark.parametrize("fixture", ["olmoe", "lfm"])
@torch.no_grad()
def test_standard_hf_export(request, fixture, tmp_path, batches):
    from transformers import AutoModelForCausalLM
    from moe_pruning.runtime import save_hf_model
    model = request.getfixturevalue(fixture)
    prune_model(model, {str(layer.index): [0, 2, 4] for layer in moe_layers(model)})
    expected = model(input_ids=batches[0]["input_ids"], use_cache=False).logits
    save_hf_model(model, tmp_path / "hf")
    restored = AutoModelForCausalLM.from_pretrained(tmp_path / "hf").eval()
    if hasattr(restored, "set_experts_implementation"):
        restored.set_experts_implementation("eager")
    actual = restored(input_ids=batches[0]["input_ids"], use_cache=False).logits
    torch.testing.assert_close(expected, actual, atol=1e-6, rtol=1e-5)
    assert restored.config.num_experts == 3
    assert not hasattr(restored.config, "expert_keep_indices")
    assert model.config.num_experts == 6
