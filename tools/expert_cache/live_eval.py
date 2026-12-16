#!/usr/bin/env python3
"""Run resumable cold-process LRU/package ABBA with exact token and placement checks."""
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import capture

POLICY_RE = re.compile(r'POLICY \S+: package (\S+), (\d+) layers ([0-9.]+) us/layer, (\d+) victim evaluations '
                       r'([0-9.]+) us/evaluation; projection ([0-9.]+) ms, (\d+) candidate scores; timed total '
                       r'([0-9.]+) ms; guard fallbacks (\d+)')


def policy_timing(text):
    match = POLICY_RE.search(text)
    if not match:
        return None
    layers = int(match.group(2))
    projection = float(match.group(6))
    return {'architecture': match.group(1), 'layers': layers, 'us_per_layer': float(match.group(3)),
            'victim_evaluations': int(match.group(4)), 'us_per_victim_evaluation': float(match.group(5)),
            'projection_ms': projection, 'projection_us_per_layer': projection * 1000 / max(layers, 1),
            'candidate_scores': int(match.group(7)), 'timed_ms': float(match.group(8)),
            'guard_fallbacks': int(match.group(9))}


def package_hash(path):
    directory = Path(path)
    files = sorted(p for p in directory.rglob('*') if p.is_file())
    if not directory.is_dir() or not files:
        raise ValueError('policy package must be a nonempty directory')
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(directory)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def gpu_free(minimum):
    processes = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'],
                               text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False).stdout
    memory = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                            text=True, stdout=subprocess.PIPE, check=False).stdout
    free = int(memory.strip()) if memory.strip().isdigit() else 0
    names = []
    for line in processes.splitlines():
        fields = [field.strip() for field in line.split(',')]
        if fields and fields[0].isdigit():
            names.append(Path(f'/proc/{fields[0]}/comm').read_text().strip())
    report = f'free VRAM {free} MiB; GPU processes: {", ".join(names) or "none"}'
    return not any(name.startswith('basalt') for name in names) and free >= minimum, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--prompt', required=True, help='comma-separated prompt token ids')
    parser.add_argument('--engine', required=True)
    parser.add_argument('--package', required=True)
    parser.add_argument('--profile', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--guard', action='store_true')
    parser.add_argument('--max-new', type=int, default=128)
    parser.add_argument('--max-context', type=int, default=8192)
    parser.add_argument('--main-homes', type=int, default=0)
    parser.add_argument('--resident-budget-gib', type=float, default=96)
    parser.add_argument('--ram-reserve-mib', type=int, default=16384)
    parser.add_argument('--expert-cache', default='600')
    parser.add_argument('--vram-reserve-mib', type=int, default=1024)
    parser.add_argument('--min-free-vram-mib', type=int, default=16384)
    parser.add_argument('--timeout', type=int, default=1800)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if min(args.max_new, args.timeout, args.main_homes) < 0 or args.max_new == 0:
        parser.error('token/time limits must be positive and placement nonnegative')
    for name in ('model', 'prompt', 'engine', 'package', 'profile', 'out'):
        setattr(args, name, str(Path(getattr(args, name)).resolve()))
    free, gpu_report = gpu_free(args.min_free_vram_mib)
    if not free:
        parser.error('another Basalt engine is active or free VRAM is below the limit: ' + gpu_report)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'gpu-preflight.txt').write_text(gpu_report + '\n')
    engine_hash = hashlib.sha256(Path(args.engine).read_bytes()).hexdigest()
    package_hash_value = package_hash(args.package)
    power = subprocess.run(['nvidia-smi', '--query-gpu=power.limit', '--format=csv,noheader'],
                           text=True, stdout=subprocess.PIPE, check=False).stdout.strip()
    common = [args.engine, '--model', args.model, '--tokens-file', args.prompt, '--max-new', str(args.max_new),
              '--spec', '0', '--diag-tier-frozen', '--resident-budget-gib', str(args.resident_budget_gib),
              '--ram-reserve-mib', str(args.ram_reserve_mib), '--expert-cache', str(args.expert_cache),
              '--vram-reserve-mib', str(args.vram_reserve_mib), '--max-context', str(args.max_context),
              '--ple-io', 'direct', '--expert-profile', args.profile, '--diag-tier-homes', str(args.main_homes)]
    for name in ('A1', 'B1', 'B2', 'A2'):
        done_path, log_path = out / f'{name}.json', out / f'{name}.log'
        command = list(common)
        if name.startswith('B'):
            command += ['--diag-tier-package', args.package]
            if args.guard:
                command += ['--diag-tier-guard']
        if done_path.exists() and not args.force:
            record = json.loads(done_path.read_text())
            if record['command'] != command or record['engine_sha256'] != engine_hash or record['package_sha256'] != package_hash_value:
                raise SystemExit(f'{name}: existing result differs; choose another output directory or --force')
            print(name, 'already complete', flush=True)
            continue
        before = capture.vmstat()
        with log_path.open('w') as log:
            log.write('command ' + json.dumps(command) + '\n')
            log.flush()
            result = capture.run_engine(command, log, args.timeout)
            after = capture.vmstat()
            log.write('vmstat before ' + repr(before) + '\nvmstat after ' + repr(after) + '\n')
            log.write('power.limit ' + power + '\n')
        if result.returncode:
            raise SystemExit(f'{name} failed; see {log_path}')
        text = log_path.read_text()
        measurement = capture.measure_log(str(log_path), [int(x.split()[1]) for x in text.splitlines() if x.startswith('T ')])
        record = {'name': name, 'command': command, 'engine_sha256': engine_hash, 'package_sha256': package_hash_value,
                  'measurement': measurement, 'policy_timing': policy_timing(text), 'process_memory': result.process_memory,
                  'timed_out': result.timed_out, 'global_vmstat_delta': {key: after[key] - before[key] for key in before}}
        done_path.write_text(json.dumps(record, indent=2) + '\n')
        print(name, f'{measurement["tok_s"]:.6f} tok/s', measurement['reads'], 'reads', flush=True)
    rows = [json.loads((out / f'{name}.json').read_text()) for name in ('A1', 'B1', 'B2', 'A2')]
    a, b = [rows[0], rows[3]], [rows[1], rows[2]]
    a_rate = sum(row['measurement']['tok_s'] for row in a) / 2
    b_rate = sum(row['measurement']['tok_s'] for row in b) / 2
    summary = {'order': ['A1', 'B1', 'B2', 'A2'], 'engine_sha256': engine_hash,
               'package_sha256': package_hash_value, 'power_limit': power, 'gpu_preflight': gpu_report,
               'guard': args.guard, 'a_tok_s': [row['measurement']['tok_s'] for row in a],
               'b_tok_s': [row['measurement']['tok_s'] for row in b],
               'a_reads': [row['measurement']['reads'] for row in a], 'b_reads': [row['measurement']['reads'] for row in b],
               'identical_tokens': len({row['measurement']['token_sha256'] for row in rows}) == 1,
               'identical_placements': len({json.dumps(row['measurement']['homes'], sort_keys=True) for row in rows}) == 1,
               'max_process_swap_kib': max(row['process_memory']['max_kib']['VmSwap'] for row in rows),
               'policy_timing': [row['policy_timing'] for row in rows],
               'global_pswpout_delta': [row['global_vmstat_delta']['pswpout'] for row in rows],
               'a_mean_tok_s': a_rate, 'b_mean_tok_s': b_rate,
               'speed_change_pct': 100 * (b_rate / a_rate - 1),
               'read_change_pct': 100 * (sum(row['measurement']['reads'] for row in b) /
                                        sum(row['measurement']['reads'] for row in a) - 1)}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    if not summary['identical_tokens'] or not summary['identical_placements']:
        raise SystemExit('ABBA requires identical generated tokens and expert placement')


if __name__ == '__main__':
    main()
