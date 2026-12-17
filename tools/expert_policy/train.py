#!/usr/bin/env python3
"""Run the training entry point owned by an expert-policy package."""
import sys
sys.dont_write_bytecode = True
import argparse
import importlib.util
import json
from pathlib import Path


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'expert_cache'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', help='directory containing training.json and training code')
    parser.add_argument('--mode', choices=('base', 'residual', 'export'), default='base')
    parser.add_argument('--corpus', help='completed baseline corpus')
    parser.add_argument('--adaptation-corpus', help='completed sequential corpus for residual replay')
    parser.add_argument('--output', required=True)
    parser.add_argument('--checkpoint', help='validation-selected frozen-context checkpoint')
    parser.add_argument('--adapter', help='residual adapter to export without retraining')
    parser.add_argument('--profile')
    parser.add_argument('--runtime', help='native runtime library to include in the package')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--tasks', help='comma-separated allowlist of adaptation task ids')
    args = parser.parse_args()
    package = Path(args.package).resolve()
    recipe = json.loads((package / 'training.json').read_text())
    module_name = recipe.get('module', '')
    if Path(module_name).name != module_name or not recipe.get('entry_point'):
        raise SystemExit('training.json needs a package-local module and entry_point')
    path = package / module_name
    sys.path.insert(0, str(package))
    spec = importlib.util.spec_from_file_location('basalt_policy_training', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    options = vars(args)
    options['corpus'] = str(Path(args.corpus).resolve()) if args.corpus else None
    options['adaptation_corpus'] = str(Path(args.adaptation_corpus).resolve()) if args.adaptation_corpus else None
    options['checkpoint'] = str(Path(args.checkpoint).resolve()) if args.checkpoint else None
    options['adapter'] = str(Path(args.adapter).resolve()) if args.adapter else None
    options['output'] = str(Path(args.output).resolve())
    options['runtime'] = str(Path(args.runtime).resolve()) if args.runtime else None
    if not options['corpus']:
        parser.error('--corpus is required')
    if options['mode'] != 'base' and not options['checkpoint']:
        parser.error('--checkpoint is required for residual training and export')
    if options['mode'] != 'base' and not options['runtime']:
        parser.error('--runtime is required to produce a complete package')
    result = getattr(module, recipe['entry_point'])(options)
    if result is not None:
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
