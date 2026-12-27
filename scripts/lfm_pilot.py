import argparse
import copy
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path
import sys

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moe_pruning.adapters import prune_model
from moe_pruning.runtime import collect, evaluate, load_model, read_batches, save_hf_model
from moe_pruning.scores import select_experts


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True, help='Local model snapshot')
    parser.add_argument('--source', type=Path, required=True, help='Model ID and revision JSON')
    parser.add_argument('--calibration', required=True)
    parser.add_argument('--dev', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--chunk-size', type=int, default=512)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    metadata = {'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'versions': {p: importlib.metadata.version(p) for p in ['torch', 'transformers', 'datasets', 'accelerate']},
                'data_sha256': {name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                               for name, path in [('calibration', args.calibration), ('dev', args.dev)]},
                'gpu': torch.cuda.get_device_name(), 'dtype': 'bfloat16', 'attention': 'eager', 'experts': 'eager'}
    root = Path(__file__).resolve().parents[1]
    metadata['code_sha256'] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for folder in ('moe_pruning', 'scripts') for p in (root / folder).glob('*.py')}
    metadata['model_config_sha256'] = hashlib.sha256((Path(args.model) / 'config.json').read_bytes()).hexdigest()
    metadata['source'] = json.loads(args.source.read_text())
    if args.resume:
        previous = json.loads((args.output / 'run.json').read_text())
        for key in ('data_sha256', 'model_config_sha256', 'source', 'versions'):
            if previous[key] != metadata[key]:
                raise ValueError(f'Resume metadata mismatch: {key}')
        write(args.output / f'resume-{time.time_ns()}.json', metadata)
    else:
        if (args.output / 'run.json').exists():
            raise FileExistsError('Use --resume for an existing run')
        write(args.output / 'run.json', metadata)

    def stage(name):
        write(args.output / 'status.json', {'stage': name, 'unix_time': time.time()})
        print(name, flush=True)

    def note(message):
        with args.report.open('a') as stream:
            stream.write(message + '\n')

    stage('loading')
    model = load_model(args.model, 'cuda', torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    stage('baseline')
    baseline = (json.loads((args.output / 'baseline.json').read_text()) if args.resume
                else evaluate(model, read_batches(args.dev, 'cuda')))
    write(args.output / 'baseline.json', baseline)
    note(f"\n## LFM: пилот {args.output.name}\n\nИсходная модель: NLL={baseline['nll']:.6f}, "
         f"PPL={baseline['ppl']:.6f}, {baseline['tokens']} целевых токенов dev. "
         "Это development-оценка, не финальный test.\n")
    stage('calibration')
    statistics = (json.loads((args.output / 'scores.json').read_text()) if args.resume
                  else collect(model, read_batches(args.calibration, 'cuda'), args.chunk_size))
    write(args.output / 'scores.json', statistics)
    note(f"Сбор статистик: {statistics['seconds']:.1f} с, peak CUDA "
         f"{statistics['peak_cuda_bytes'] / 2**30:.2f} GiB.\n\n"
         "| Метод | Доля экспертов | NLL | ΔNLL | PPL | Удалено параметров |\n"
         "|---|---:|---:|---:|---:|---:|")
    results = json.loads((args.output / 'results.json').read_text()) if args.resume else []
    for fraction in (0.25, 0.5):
        for method in ('abs', 'token', 'frequency', 'reap', 'hope'):
            name = f'{method}-{int(100 * fraction)}'
            if any(r['method'] == method and r['expert_fraction'] == fraction for r in results):
                continue
            stage(name)
            recipe = select_experts(statistics['layers'], method, fraction)
            if method == 'abs':
                assert recipe == select_experts(statistics['layers'], 'layer', fraction)
            candidate = copy.deepcopy(model)
            before = sum(p.numel() for p in candidate.parameters())
            prune_model(candidate, recipe)
            after = sum(p.numel() for p in candidate.parameters())
            measured = evaluate(candidate, read_batches(args.dev, 'cuda'))
            output = args.output / name
            save_hf_model(candidate, output, tokenizer)
            result = {'method': method, 'expert_fraction': fraction, 'keep': recipe,
                      'evaluation': measured, 'delta_nll': measured['nll'] - baseline['nll'],
                      'parameters_before': before, 'parameters_after': after,
                      'removed_parameter_fraction': 1 - after / before, 'checkpoint': str(output)}
            write(args.output / f'{name}.json', result)
            results.append(result)
            write(args.output / 'results.json', results)
            note(f"| {method} | {fraction:.0%} | {measured['nll']:.6f} | {result['delta_nll']:+.6f} | "
                 f"{measured['ppl']:.6f} | {result['removed_parameter_fraction']:.2%} |")
            del candidate
            torch.cuda.empty_cache()
    stage('complete')
    note('\nПилот завершён. abs и layer выбирают одинаковые наборы. '
         'Выводы об устойчивости потребуют повторов и независимой финальной выборки.\n')


if __name__ == '__main__':
    main()
