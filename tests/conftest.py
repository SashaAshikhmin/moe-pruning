import pytest
import torch
from transformers import OlmoeConfig, OlmoeForCausalLM


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.manual_seed(17)
    torch.set_num_threads(1)


@pytest.fixture
def olmoe():
    config = OlmoeConfig(vocab_size=41, hidden_size=16, intermediate_size=24,
                        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                        num_experts=6, num_experts_per_tok=2, norm_topk_prob=False,
                        pad_token_id=0, eos_token_id=2, max_position_embeddings=64)
    model = OlmoeForCausalLM(config).eval()
    if hasattr(model, "set_experts_implementation"):
        model.set_experts_implementation("eager")
    return model


@pytest.fixture
def lfm():
    transformers = __import__("transformers")
    if not hasattr(transformers, "Lfm2MoeForCausalLM"):
        pytest.skip("LFM requires project-local transformers 5.9.0")
    config = transformers.Lfm2MoeConfig(
        vocab_size=41, hidden_size=16, intermediate_size=24, moe_intermediate_size=12,
        num_hidden_layers=3, num_dense_layers=1, num_attention_heads=4, num_key_value_heads=2,
        num_experts=6, num_experts_per_tok=2, layer_types=["conv", "full_attention", "conv"],
        norm_topk_prob=True, use_expert_bias=True, routed_scaling_factor=1.7, pad_token_id=0, eos_token_id=2,
        bos_token_id=1, max_position_embeddings=64)
    model = transformers.Lfm2MoeForCausalLM(config).eval()
    model.set_experts_implementation("eager")
    for decoder in model.model.layers:
        if hasattr(decoder.feed_forward, "expert_bias"):
            decoder.feed_forward.expert_bias.copy_(torch.linspace(-0.02, 0.02, 6))
    return model


@pytest.fixture
def batches():
    ids = torch.tensor([[1, 4, 5, 6, 7, 2]])
    return [{"input_ids": ids, "attention_mask": torch.ones_like(ids),
             "text_mask": torch.tensor([[False, True, True, True, True, False]]), "domain": "web"}]
