import copy
import math

import numpy as np
from scipy.stats import spearmanr

from .adapters import moe_layers
from .runtime import evaluate


def single_deletions(model, candidates, batches_factory):
    layers = {layer.index: layer for layer in moe_layers(model)}
    candidates = [(int(layer), int(expert)) for layer, expert in candidates]
    if not candidates:
        raise ValueError("Candidate list is empty")
    if len(set(candidates)) != len(candidates):
        raise ValueError("Duplicate deletion candidate")
    for index, expert in candidates:
        layer = layers[index]
        if expert not in range(layer.num_experts):
            raise ValueError("Expert index out of range")
        layer.validate_keep([i for i in range(layer.num_experts) if i != expert])
    baseline = evaluate(model, batches_factory())
    results = []
    for index, expert in candidates:
        layer = layers[index]
        decoder = model.model.layers[index]
        name = "mlp" if layer.kind == "olmoe" else "feed_forward"
        original = layer.block
        temporary = copy.copy(layer)
        temporary.block = copy.deepcopy(original)
        temporary.prune([i for i in range(layer.num_experts) if i != expert])
        try:
            setattr(decoder, name, temporary.block)
            measured = evaluate(model, batches_factory())
            if measured["tokens"] != baseline["tokens"]:
                raise ValueError("Evaluation token count changed between candidates")
            results.append({"layer": index, "expert": expert, "delta_nll": measured["nll"] - baseline["nll"],
                            "evaluation": measured})
        finally:
            setattr(decoder, name, original)
    return {"baseline": baseline, "deletions": results}


def rank_summary(results, scores):
    groups = {"pooled": results}
    for row in results:
        groups.setdefault(str(row["layer"]), []).append(row)
    report = {}
    for group, rows in groups.items():
        report[group] = {}
        damage = np.asarray([row["delta_nll"] for row in rows])
        for method in ("abs", "layer", "token", "frequency", "reap"):
            values = np.asarray([scores[str(row["layer"])][method][row["expert"]] for row in rows])
            correlation = None
            if len(rows) >= 3 and np.ptp(values) > 0 and np.ptp(damage) > 0:
                correlation = float(spearmanr(values, damage).statistic)
            count = max(1, math.ceil(len(rows) * 0.1))
            order = sorted(range(len(rows)), key=lambda i: (values[i], rows[i]["layer"], rows[i]["expert"]))
            report[group][method] = {"spearman": correlation, "candidates": len(rows),
                                      "bottom_count": count, "bottom_delta_nll": float(damage[order[:count]].mean())}
    return report
