import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('lfm_ablation', Path(__file__).parents[1] / 'scripts/lfm_ablation.py')
ablation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ablation)


def test_matched_quotas_and_original_ids():
    scores = {'2': {'num_experts': 6, 'top_k': 2, 'abs': [6, 1, 5, 2, 4, 3]},
              '3': {'num_experts': 6, 'top_k': 2, 'abs': [1, 6, 2, 5, 3, 4]}}
    first = ablation.fixed_quotas(scores, 'abs', {'2': 3, '3': 4})
    assert first == {'2': [0, 2, 4], '3': [1, 3, 4, 5]}
    second = {'2': [0, 2], '3': [1, 3]}
    assert ablation.compose(first, second) == {'2': [0, 4], '3': [3, 5]}
