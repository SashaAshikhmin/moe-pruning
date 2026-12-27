from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class MoeLayer:
    index: int
    block: nn.Module
    input_norm: nn.Module
    kind: str

    @property
    def num_experts(self):
        return self.block.gate.weight.shape[0]

    @property
    def router(self):
        return self.block if hasattr(self.block, "top_k") else self.block.gate

    @property
    def top_k(self):
        return self.router.top_k

    def validate_keep(self, keep):
        keep = list(keep)
        if keep != sorted(set(keep)) or len(keep) < self.top_k:
            raise ValueError("Keep indices must be sorted, unique, and retain at least top_k experts")
        if not keep or keep[0] < 0 or keep[-1] >= self.num_experts:
            raise ValueError("Expert index out of range")
        return keep

    def route(self, x, keep=None):
        keep = self.validate_keep(range(self.num_experts) if keep is None else keep)
        ids = torch.tensor(keep, device=x.device)
        logits = F.linear(x, self.block.gate.weight[ids])
        if self.kind == "olmoe":
            probabilities = logits.softmax(-1, dtype=torch.float32)
            weights, selected = probabilities.topk(self.top_k, dim=-1)
            if self.router.norm_topk_prob:
                weights = weights / weights.sum(-1, keepdim=True)
            weights = weights.to(x.dtype)
        else:
            probabilities = logits.sigmoid()
            scores = probabilities
            if self.block.use_expert_bias:
                scores = scores + self.block.expert_bias[ids]
            selected = scores.topk(self.top_k, dim=-1).indices
            weights = probabilities.gather(1, selected)
            if self.router.norm_topk_prob:
                weights = weights / (weights.sum(-1, keepdim=True) + 1e-6)
            weights = weights * self.router.routed_scaling_factor
        return weights, ids[selected]

    def expert(self, index, x):
        experts = self.block.experts
        if isinstance(experts, nn.ModuleList):
            return experts[index](x)
        gate, up = F.linear(x, experts.gate_up_proj[index]).chunk(2, dim=-1)
        return F.linear(experts.act_fn(gate) * up, experts.down_proj[index])

    def all_experts(self, x):
        return torch.stack([self.expert(i, x) for i in range(self.num_experts)])

    def candidate_outputs(self, x):
        routes = [self.route(x)]
        for removed in range(self.num_experts):
            routes.append(self.route(x, [i for i in range(self.num_experts) if i != removed]))
        needed = torch.zeros(len(x), self.num_experts, dtype=torch.bool, device=x.device)
        for _, selected in routes:
            needed.scatter_(1, selected, True)
        outputs = x.new_zeros(self.num_experts, *x.shape)
        evaluations = 0
        for expert in range(self.num_experts):
            tokens = torch.where(needed[:, expert])[0]
            if tokens.numel():
                outputs[expert, tokens] = self.expert(expert, x[tokens])
                evaluations += tokens.numel()
        return outputs, routes, evaluations

    def combine(self, outputs, weights, selected):
        result = outputs.new_zeros(outputs.shape[1:])
        order = selected.argsort(dim=-1)
        selected = selected.gather(1, order)
        weights = weights.gather(1, order)
        tokens = torch.arange(outputs.shape[1], device=outputs.device)
        for slot in range(selected.shape[1]):
            contribution = outputs[selected[:, slot], tokens] * weights[:, slot, None]
            result.add_(contribution.to(result.dtype))
        return result

    def replay(self, x, keep=None, outputs=None):
        weights, selected = self.route(x, keep)
        if outputs is None:
            outputs = self.all_experts(x)
        return self.combine(outputs, weights, selected)

    def prune(self, keep):
        keep = self.validate_keep(keep)
        block = self.block
        gate = block.gate
        ids = torch.tensor(keep, device=gate.weight.device)
        gate.weight = nn.Parameter(gate.weight[ids].detach().clone(), requires_grad=False)
        if getattr(gate, "bias", None) is not None:
            gate.bias = nn.Parameter(gate.bias[ids].detach().clone(), requires_grad=False)
        if hasattr(gate, "out_features"):
            gate.out_features = len(keep)
        for module in (block, gate, block.experts):
            if hasattr(module, "num_experts"):
                module.num_experts = len(keep)
        if isinstance(block.experts, nn.ModuleList):
            block.experts = nn.ModuleList([block.experts[i] for i in keep])
        else:
            for name in ("gate_up_proj", "down_proj"):
                value = getattr(block.experts, name)
                setattr(block.experts, name, nn.Parameter(value[ids].detach().clone(), requires_grad=False))
        if getattr(block, "use_expert_bias", False):
            block.expert_bias = block.expert_bias[ids].clone()


def moe_layers(model):
    kind = model.config.model_type
    if kind not in {"olmoe", "lfm2_moe"}:
        raise ValueError(f"Unsupported model type: {kind}")
    layers = []
    for index, decoder in enumerate(model.model.layers):
        if kind == "olmoe":
            block, norm = decoder.mlp, decoder.post_attention_layernorm
        else:
            block, norm = decoder.feed_forward, decoder.ffn_norm
        if hasattr(block, "experts"):
            layers.append(MoeLayer(index, block, norm, kind))
    if not layers:
        raise ValueError("No supported MoE layers found")
    return layers


def prune_model(model, keep_by_layer):
    layers = {str(layer.index): layer for layer in moe_layers(model)}
    if set(keep_by_layer) - set(layers):
        raise ValueError("Unknown layer in pruning recipe")
    for key, keep in keep_by_layer.items():
        layers[key].validate_keep(keep)
    previous = getattr(model.config, "expert_keep_indices", {})
    recipe = dict(previous)
    for key, keep in keep_by_layer.items():
        old_ids = previous.get(key, list(range(layers[key].num_experts)))
        recipe[key] = [old_ids[i] for i in keep]
        layers[key].prune(keep)
    model.config.expert_keep_indices = recipe
    return model
