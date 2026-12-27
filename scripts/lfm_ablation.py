import argparse
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moe_pruning.adapters import prune_model
from moe_pruning.runtime import collect, evaluate, load_model, read_batches
from moe_pruning.scores import select_experts, solve_hope

def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def fixed_quotas(scores, method, quotas):
    keep = {}
    for key, row in scores.items():
        n = row['num_experts']
        count = n - quotas[key]
        if not row['top_k'] <= quotas[key] <= n:
            raise ValueError('Invalid quota')
        removed = (solve_hope(row['hope_matrix'], count) if method == 'hope' else
                   sorted(range(n), key=lambda i: (row[method][i], i))[:count])
        keep[key] = [i for i in range(n) if i not in removed]
    return keep


def compose(first, second):
    return {key: [first[key][i] for i in indices] for key, indices in second.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True, help='Local model snapshot')
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--dev', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True, help='Directory with uniform-run JSON files')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    old = json.loads((args.previous / 'run.json').read_text())
    inputs = {
        'calibration': args.calibration,
        'dev': args.dev,
        'scores': args.previous / 'scores.json',
        'baseline': args.previous / 'baseline.json',
        'model_config': args.model / 'config.json',
    }
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in inputs.items()}
    for name in ('calibration', 'dev'):
        if hashes[name] != old['data_sha256'][name]:
            raise ValueError(f'{name} does not match the uniform run')
    if hashes['model_config'] != old['model_config_sha256']:
        raise ValueError('Model configuration does not match the uniform run')

    scores = json.loads(inputs['scores'].read_text())['layers']
    baseline = json.loads(inputs['baseline'].read_text())
    root = Path(__file__).resolve().parents[1]
    code_files = [Path(__file__).resolve(), *sorted((root / 'moe_pruning').glob('*.py'))]
    code_hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in code_files}

    torch.manual_seed(42)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    metadata = {'input_sha256': hashes, 'code_sha256': code_hashes, 'source': old['source'],
                'seed': 42,
                'versions': {p: importlib.metadata.version(p) for p in ['torch', 'transformers', 'accelerate']},
                'global_min_experts': 4, 'control_selection': 'minimum overall dev NLL per budget',
                'iterative': 'uniform 32 -> 24 -> 16, abs and token, same 1M documents',
                'gpu': torch.cuda.get_device_name(), 'dtype': 'bfloat16'}
    if (args.output / 'run.json').exists():
        if json.loads((args.output / 'run.json').read_text()) != metadata:
            raise ValueError('Resume metadata mismatch')
    else:
        write(args.output / 'run.json', metadata)
    results = json.loads((args.output / 'results.json').read_text()) if (args.output / 'results.json').exists() else []

    def stage(name):
        write(args.output / 'status.json', {'stage': name, 'unix_time': time.time()})
        print(name, flush=True)

    def report():
        lines = ['# LFM: глобальные квоты и пересчёт', '',
                 'Калибровка 1M, dev 250k, прежние документы и seed=42. Минимум глобального отбора: 4 эксперта на слой. Top-k=4 сохраняется.', '',
                 'Контрольные квоты выбираются по минимуму общей dev CE среди abs/layer/token отдельно для каждого бюджета. Это выбор по dev, не независимый test. Пересчёт: равные квоты 32 → 24 → 16, те же калибровочные документы.', '',
                 'Сохраняются статистики, рецепты исходных ID и метрики; новые полные веса не экспортируются. Рецепты применяются к исходной модели.', '',
                 '| Вариант | CE | PPL | ΔCE | Мин./макс. экспертов |',
                 '|---|---:|---:|---:|---:|']
        for row in results:
            counts = list(row['quotas'].values())
            lines.append(f"| {row['name']} | {row['evaluation']['nll']:.6f} | {row['evaluation']['ppl']:.6f} | {row['delta_nll']:+.6f} | {min(counts)}/{max(counts)} |")
        lines += ['', f'Артефакты: `{args.output}`. Доменные CE/PPL находятся в evaluation каждого результата.']
        (args.output / 'summary.md').write_text('\n'.join(lines) + '\n')

    report()
    stage('loading')
    model = load_model(args.model, 'cuda', torch.bfloat16)
    before = sum(p.numel() for p in model.parameters())

    def run(name, recipe, extra=None):
        existing = next((r for r in results if r['name'] == name), None)
        if existing:
            if existing['keep'] != recipe:
                raise ValueError('Resume recipe mismatch')
            return existing
        stage(name)
        candidate = copy.deepcopy(model)
        prune_model(candidate, recipe)
        measured = evaluate(candidate, read_batches(args.dev, 'cuda'))
        row = {'name': name, 'keep': recipe, 'quotas': {k: len(v) for k, v in recipe.items()},
               'evaluation': measured, 'delta_nll': measured['nll'] - baseline['nll'],
               'parameters_before': before, 'parameters_after': sum(p.numel() for p in candidate.parameters()),
               **(extra or {})}
        write(args.output / f'{name}.json', row)
        results.append(row)
        write(args.output / 'results.json', results)
        report()
        print(f"{name}: CE={measured['nll']:.6f}", flush=True)
        del candidate
        torch.cuda.empty_cache()
        return row

    for fraction in (0.25, 0.5):
        for method in ('abs', 'layer', 'token'):
            recipe = select_experts(scores, method, fraction, global_budget=True, min_experts=4)
            assert sum(len(v) for v in recipe.values()) == int(704 * (1 - fraction))
            run(f'global-{method}-{int(100*fraction)}', recipe)
    for fraction in (25, 50):
        options = [r for r in results if r['name'].startswith('global-') and r['name'].endswith(f'-{fraction}')]
        winner = min(options, key=lambda r: (r['evaluation']['nll'], r['name']))
        for method in ('frequency', 'reap', 'hope'):
            recipe = fixed_quotas(scores, method, winner['quotas'])
            run(f'matched-{method}-{fraction}', recipe, {'quota_source': winner['name']})
    for method in ('abs', 'token'):
        first = select_experts(scores, method, 0.25)
        path = args.output / f'recalibrated-{method}.json'
        if path.exists():
            recalibrated = json.loads(path.read_text())
        else:
            stage(f'recalibration-{method}')
            candidate = copy.deepcopy(model)
            prune_model(candidate, first)
            recalibrated = collect(candidate, read_batches(args.calibration, 'cuda'), 512)
            write(path, recalibrated)
            del candidate
            torch.cuda.empty_cache()
        second = fixed_quotas(recalibrated['layers'], method, {k: 16 for k in first})
        recipe = compose(first, second)
        assert all(len(v) == 16 for v in recipe.values())
        run(f'iterative-{method}-50', recipe, {'first_stage_keep': first, 'recalibration_seconds': recalibrated['seconds']})
    stage('complete')


if __name__ == '__main__':
    main()
