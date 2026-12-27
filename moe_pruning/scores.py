import math

import torch


class LayerStats:
    def __init__(self, layer, chunk_size=128):
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        self.layer = layer
        self.chunk_size = chunk_size
        e = layer.num_experts
        self.tokens = 0
        self.h_norm_sum = torch.zeros((), dtype=torch.float32)
        self.abs_sum = torch.zeros(e, dtype=torch.float32)
        self.relative_sum = torch.zeros(e, dtype=torch.float32)
        self.frequency = torch.zeros(e, dtype=torch.int64)
        self.reap_sum = torch.zeros(e, dtype=torch.float32)
        self.pair_sum = torch.zeros(e, e, dtype=torch.float32)
        self.pair_count = torch.zeros(e, e, dtype=torch.int64)
        self.expert_token_evaluations = 0

    @torch.no_grad()
    def update(self, x, h, mask):
        x = x.reshape(-1, x.shape[-1])[mask.reshape(-1).bool()]
        h = h.reshape(-1, h.shape[-1])[mask.reshape(-1).bool()]
        layer = self.layer
        e = layer.num_experts
        if e <= layer.top_k:
            raise ValueError("No further expert can be removed with fixed top_k")
        for start in range(0, x.shape[0], self.chunk_size):
            part = x[start:start + self.chunk_size]
            norms = h[start:start + self.chunk_size].float().norm(dim=-1)
            outputs, routes, evaluations = layer.candidate_outputs(part)
            weights, selected = routes[0]
            original = layer.combine(outputs, weights, selected)
            for expert in range(e):
                changed = layer.combine(outputs, *routes[expert + 1])
                delta = (original.float() - changed.float()).norm(dim=-1)
                self.abs_sum[expert] += delta.sum().cpu()
                self.relative_sum[expert] += (delta / (norms + 1e-6)).sum().cpu()
            active = torch.zeros(part.shape[0], e, device=x.device, dtype=torch.float32)
            active.scatter_(1, selected, 1)
            contributions = torch.zeros_like(active)
            magnitudes = outputs.float().norm(dim=-1).T
            contributions.scatter_(1, selected, magnitudes.gather(1, selected) * weights.float())
            self.frequency += active.sum(0).to(device="cpu", dtype=torch.int64)
            self.reap_sum += contributions.sum(0).cpu()
            self.pair_sum += (contributions.T @ contributions).cpu()
            self.pair_count += (active.T @ active).to(device="cpu", dtype=torch.int64)
            self.h_norm_sum += norms.sum().cpu()
            self.tokens += len(part)
            self.expert_token_evaluations += evaluations

    def result(self):
        if not self.tokens:
            raise ValueError("No calibration tokens")
        absolute = self.abs_sum / self.tokens
        return {
            "tokens": self.tokens,
            "top_k": self.layer.top_k,
            "num_experts": self.layer.num_experts,
            "mean_h_norm": (self.h_norm_sum / self.tokens).item(),
            "abs": absolute.tolist(),
            "layer": (absolute / (self.h_norm_sum / self.tokens + 1e-6)).tolist(),
            "token": (self.relative_sum / self.tokens).tolist(),
            "frequency": self.frequency.tolist(),
            "reap": (self.reap_sum / self.frequency.clamp_min(1)).tolist(),
            "hope_matrix": (self.pair_sum / self.pair_count.clamp_min(1)).tolist(),
            "expert_token_evaluations": self.expert_token_evaluations,
        }


def select_experts(scores, method, fraction, global_budget=False, min_experts=None):
    if not 0 <= fraction < 1:
        raise ValueError("fraction must lie in [0, 1)")
    if method not in {"abs", "layer", "token", "frequency", "reap", "hope"}:
        raise ValueError(f"Unknown method: {method}")
    if global_budget and method == "hope":
        raise ValueError("HOPE currently supports only per-layer quotas")
    keep = {key: list(range(row["num_experts"])) for key, row in scores.items()}
    minimum = {key: max(row["top_k"], min_experts or 0) for key, row in scores.items()}
    for key in scores:
        if minimum[key] > len(keep[key]):
            raise ValueError("min_experts exceeds layer size")
    if global_budget:
        target = math.floor(sum(map(len, keep.values())) * fraction)
        candidates = sorted((float(row[method][i]), int(key), i)
                            for key, row in scores.items() for i in keep[key])
        if any(not math.isfinite(value) for value, _, _ in candidates):
            raise ValueError("Non-finite score")
        removed = 0
        for _, layer, expert in candidates:
            key = str(layer)
            if removed == target:
                break
            if len(keep[key]) > minimum[key]:
                keep[key].remove(expert)
                removed += 1
        if removed != target:
            raise ValueError("Requested budget is infeasible")
    else:
        for key, row in scores.items():
            count = math.floor(len(keep[key]) * fraction)
            if len(keep[key]) - count < minimum[key]:
                raise ValueError("Requested budget is infeasible")
            if method == "hope":
                removed = solve_hope(row["hope_matrix"], count)
            else:
                values = row[method]
                if len(values) != len(keep[key]) or not all(math.isfinite(v) for v in values):
                    raise ValueError("Invalid scores")
                removed = sorted(keep[key], key=lambda i: (values[i], i))[:count]
            keep[key] = [i for i in keep[key] if i not in removed]
    return keep


def solve_hope(matrix, count):
    import numpy as np
    from scipy.optimize import minimize

    matrix = np.asarray(matrix, dtype=np.float64)
    n = len(matrix)
    if matrix.shape != (n, n) or not np.isfinite(matrix).all():
        raise ValueError("Invalid HOPE matrix")
    if count == 0:
        return []
    scale = np.abs(matrix).max()
    if scale > 0:
        matrix = matrix / scale
    result = minimize(lambda b: b @ matrix @ b, np.full(n, count / n),
                      jac=lambda b: 2 * matrix @ b, method="SLSQP",
                      bounds=[(0, 1)] * n,
                      constraints={"type": "eq", "fun": lambda b: b.sum() - count},
                      options={"maxiter": 1000, "ftol": 1e-12})
    if not result.success:
        raise RuntimeError(f"HOPE solver failed: {result.message}")
    return np.argsort(-result.x, kind="stable")[:count].tolist()
