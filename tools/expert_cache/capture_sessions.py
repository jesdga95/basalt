#!/usr/bin/env python3
"""Capture sequential, independent user tasks on one persistent engine, preserving whole-session splits."""
import sys
sys.dont_write_bytecode = True
import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

import capture
import sequence_data


def interleave_sources(tasks, seed):
    groups = collections.defaultdict(list)
    for task in tasks:
        groups[task['source']].append(task)
    for rows in groups.values():
        random.Random(seed).shuffle(rows)
    out = []
    while any(groups.values()):
        for source in sorted(groups):
            if groups[source]:
                out.append(groups[source].pop())
    return out


def make_sessions(manifest, train_sessions=10, eval_sessions=3):
    sessions = []
    for split, count, size in (('train', train_sessions, 4), ('validation', eval_sessions, 5), ('test', eval_sessions, 5)):
        tasks = [t for t in manifest['tasks'] if t['status'] == 'ok' and t['split'] == split]
        tasks = interleave_sources(tasks, 1000)
        needed = count * size
        if len(tasks) < needed:
            raise ValueError(f'need {needed} {split} tasks, found {len(tasks)}')
        for index in range(count):
            members = tasks[index * size:(index + 1) * size]
            sessions.append({'id': f'session-{split}-{index:02d}', 'source': 'session/mixed', 'split': split,
                             'users': [t['users'][0] for t in members],
                             'tools_by_turn': [t.get('tools') for t in members],
                             'session_tasks': [{'id': t.get('slug') or t['id'], 'source': t['source'], 'split': split}
                                               for t in members]})
    return sessions


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--engine', required=True)
    ap.add_argument('--profile', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--resident-budget-gib', type=float, default=96)
    ap.add_argument('--ram-reserve-mib', type=int, default=16384)
    ap.add_argument('--expert-cache', default='600')
    ap.add_argument('--vram-reserve-mib', type=int, default=1024)
    ap.add_argument('--max-context', type=int, default=34000)
    ap.add_argument('--max-new', type=int, default=160)
    ap.add_argument('--trace-stride', type=int, default=1)
    ap.add_argument('--trace-events', type=int, default=65536)
    ap.add_argument('--router-scores', action='store_true', help='capture scalar raw router logits and selection bias')
    ap.add_argument('--router-trace-limit', type=int, default=65536)
    ap.add_argument('--router-context', type=int, choices=(0, 16, 32), default=0)
    ap.add_argument('--main-homes', type=int, default=-1, help='fixed permanent main-card experts per layer; -1 is automatic')
    ap.add_argument('--train-sessions', type=int, default=10)
    ap.add_argument('--eval-sessions', type=int, default=3)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--swap-guard', action='store_true')
    ap.add_argument('--session', help='capture only this deterministic session id')
    ap.add_argument('--policy', choices=('lru', 'package'), default='lru')
    ap.add_argument('--policy-model', help='policy package directory for --policy package')
    args = ap.parse_args()
    args.spec = 0
    if args.main_homes < -1 or args.router_trace_limit < 1:
        ap.error('--main-homes must be nonnegative or -1; router trace limit must be positive')
    if args.policy == 'package' and not args.policy_model:
        ap.error('--policy package needs --policy-model')
    for name in ('corpus', 'model', 'engine', 'profile', 'out'):
        setattr(args, name, str(Path(getattr(args, name)).resolve()))
    if args.policy_model:
        args.policy_model = str(Path(args.policy_model).resolve())
    source_path = Path(args.corpus) / 'manifest.json'
    source_raw = source_path.read_bytes()
    source = json.loads(source_raw)
    sessions = make_sessions(source, args.train_sessions, args.eval_sessions)
    if args.session:
        sessions = [s for s in sessions if s['id'] == args.session]
        if not sessions:
            ap.error(f'unknown session id: {args.session}')
    out = Path(args.out)
    for name in ('prompts', 'outputs', 'logs', 'traces'):
        (out / name).mkdir(parents=True, exist_ok=True)
    if args.router_scores:
        (out / 'router').mkdir(parents=True, exist_ok=True)
    _, tk, template = capture.tokenizer_for(args.model)
    engine_path = Path(args.engine)
    with engine_path.open('rb') as f:
        engine_hash = hashlib.file_digest(f, 'sha256').hexdigest()
    capture.ENGINE_HASHES[args.engine] = engine_hash
    manifest_path = out / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'tasks': []}
    previous = {t['id']: t for t in manifest['tasks']}
    manifest.update({'status': 'running', 'model': args.model, 'model_id': source.get('model_id'),
                     'engine_sha256': engine_hash, 'scope': 'Independent sequential user tasks on one engine per session; no concurrency',
                     'source_corpus': {'manifest': str(source_path), 'sha256': hashlib.sha256(source_raw).hexdigest()},
                     'common_flags': {'max_new': args.max_new, 'spec': 0, 'resident_budget_gib': args.resident_budget_gib,
                                      'ram_reserve_mib': args.ram_reserve_mib, 'expert_cache': args.expert_cache,
                                      'vram_reserve_mib': args.vram_reserve_mib, 'max_context': args.max_context,
                                      'trace_stride': args.trace_stride, 'trace_events': args.trace_events,
                                      'main_homes': args.main_homes, 'multi_turn': True, 'independent_turns': True,
                                      'router_scores': args.router_scores, 'router_trace_limit': args.router_trace_limit,
                                      'router_context': args.router_context,
                                      'policy': args.policy, 'policy_model': args.policy_model, 'swap_guard': args.swap_guard}})
    for index, task in enumerate(sessions, 1):
        slug = task['id']
        record = {**task, 'slug': slug, 'status': 'pending', 'profile': args.profile,
                  'log': str(out / 'logs' / f'{slug}.log'), 'trace': str(out / 'traces' / f'{slug}.bin'),
                  'output': str(out / 'outputs' / f'{slug}.txt')}
        if args.router_scores:
            record['router_trace'] = str(out / 'router' / f'{slug}.bin')
        record = capture.capture_multi_turn(args, task, record, tk, template, previous.get(slug),
                                            manifest.get('engine_sha256'), independent_turns=True)
        if record['status'] == 'ok':
            sequence = sequence_data.read_sequence(record['trace'])
            if int(sequence['reset_before'].sum()) != len(task['users']):
                record['status'] = 'failed'
                record['error'] = 'request reset count does not match session tasks'
        manifest['tasks'] = [t for t in manifest['tasks'] if t['id'] != slug] + [record]
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        print(f'[{index}/{len(sessions)}] {slug}: {record["status"]}', flush=True)
        if record['status'] == 'failed':
            manifest['status'] = 'failed'
            manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
            raise SystemExit(1)
    manifest['status'] = 'complete'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print('SESSION_CAPTURE_DONE', manifest_path, flush=True)


if __name__ == '__main__':
    main()
