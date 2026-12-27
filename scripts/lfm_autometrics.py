import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root = Path(config['output'])
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'HF_HUB_OFFLINE'):
        env.pop(key, None)
    env.update(HF_HOME=config['hf_home'], HF_HUB_DISABLE_XET='1', OMP_NUM_THREADS='8',
               TOKENIZERS_PARALLELISM='false')
    if config.get('offline', False):
        env.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1')
    write(root / 'config.json', config)
    for task, shots in config['tasks'].items():
        for name, checkpoint in config['models'].items():
            output = root / name / task
            output.mkdir(parents=True, exist_ok=True)
            complete = output / 'complete.json'
            if complete.exists():
                continue
            command = [sys.executable, '-u', '-m', 'lm_eval', '--model', 'hf',
                       '--model_args', f'pretrained={checkpoint},dtype=bfloat16,max_length=4096,attn_implementation=eager,experts_implementation=eager',
                       '--tasks', task, '--num_fewshot', str(shots),
                       '--batch_size', str(config['batch_size']),
                       '--max_batch_size', str(config.get('max_batch_size', 16)), '--seed', '42',
                       '--output_path', str(output), '--log_samples']
            write(output / 'command.json', command)
            write(root / 'status.json', {'state': 'running', 'model': name, 'task': task, 'time': time.time()})
            print(f'{name}: {task}, {shots}-shot', flush=True)
            start = time.monotonic()
            with (output / 'run.log').open('w') as log:
                result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            files = list(output.rglob('results_*.json'))
            if result.returncode or not files:
                write(root / 'status.json', {'state': 'failed', 'model': name, 'task': task,
                                             'exit_code': result.returncode, 'log': str(output / 'run.log')})
                raise RuntimeError(f'{name}/{task} failed; see {output / "run.log"}')
            write(complete, {'seconds': time.monotonic() - start, 'results': [str(p) for p in files]})
    write(root / 'status.json', {'state': 'complete', 'time': time.time()})


if __name__ == '__main__':
    main()
