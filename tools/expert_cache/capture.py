#!/usr/bin/env python3
"""Capture full expert-routing traces from raw tasks.jsonl prompts, using one Basalt pack's own tokenizer."""
import sys
sys.dont_write_bytecode = True
import argparse
import collections
import hashlib
import json
import os
import random
import re
import subprocess
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'tools'), str(Path(__file__).resolve().parent)]
from model_file import ModelFile  # noqa: E402
from tokenizer import Tokenizer  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
import trace_model  # noqa: E402
import router_scores  # noqa: E402


def vmstat():
    keys = {'pswpin', 'pswpout', 'pgmajfault'}
    return {x.split()[0]: int(x.split()[1]) for x in Path('/proc/vmstat').read_text().splitlines() if x.split()[0] in keys}


class ProcessMonitor:
    def __init__(self, pid):
        self.pid = pid
        self.samples = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def sample(self):
        try:
            text = Path(f'/proc/{self.pid}/status').read_text()
            fields = {x.split(':')[0]: x.split(':', 1)[1].strip() for x in text.splitlines() if ':' in x}
            self.samples.append({key: int(fields[key].split()[0]) for key in ('VmRSS', 'VmSwap', 'VmPin', 'VmLck')})
        except (OSError, KeyError, ValueError):
            pass

    def run(self):
        self.sample()
        while not self.stop.wait(.5):
            self.sample()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
        self.sample()
        keys = ('VmRSS', 'VmSwap', 'VmPin', 'VmLck')
        return {'pid': self.pid, 'samples': len(self.samples),
                'max_kib': {key: max((s[key] for s in self.samples), default=0) for key in keys},
                'last_kib': {key: self.samples[-1][key] for key in keys} if self.samples else {}}


def run_engine(command, log, timeout=1800):
    with subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                          env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}) as proc:
        monitor = ProcessMonitor(proc.pid)
        timed_out = False
        try:
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            returncode = proc.wait()
        memory = monitor.close()
    result = subprocess.CompletedProcess(command, returncode)
    result.timed_out = timed_out
    result.process_memory = memory
    return result


def assign_splits(tasks, preserve=False):
    if preserve:
        if any(t.get('split') not in ('train', 'validation', 'test') for t in tasks):
            raise ValueError('--keep-task-splits needs train/validation/test on every task')
        return tasks
    groups = {}
    for task in tasks:
        groups.setdefault(task['source'], []).append(task)
    ordered = []
    for source, rows in groups.items():
        seed = int.from_bytes(hashlib.sha256(source.encode()).digest()[:8], 'little')
        random.Random(seed).shuffle(rows)
        for i, task in enumerate(rows):
            task['split'] = 'train' if i % 10 < 8 else 'validation' if i % 10 == 8 else 'test'
        ordered.extend(rows)
    return ordered


def select_per_source(tasks, limit):
    if limit is None:
        return tasks
    counts = collections.Counter()
    selected = []
    for task in tasks:
        if counts[task['source']] < limit:
            selected.append(task)
            counts[task['source']] += 1
    return selected


def tokenizer_for(model):
    mf = ModelFile(model)
    vocab = json.loads(mf.read('tokenizer/vocab.json'))
    tokens = [None] * len(vocab)
    for token, i in vocab.items():
        tokens[i] = token
    merges = mf.read('tokenizer/merges.txt').decode().replace('\r\n', '\n').split('\n')
    types = json.loads(mf.read('tokenizer/token_type.json'))
    pre = json.loads(mf.read('tokenizer/tokenizer.json')).get('pre', 'qwen35')
    tk = Tokenizer(tokens, merges, types, pre=pre)
    template = ChatTemplate(mf.read('tokenizer/chat_template.jinja').decode())
    return mf, tk, template


VRAM_RE = re.compile(r'VRAM expert tier (?:[0-9.]+ GiB, )?(\d+) of (\d+) experts per layer')


def hydrate_vram(record):
    measurement = record.get('measurement', {})
    if measurement.get('vram_per_layer') is None and record.get('log'):
        match = VRAM_RE.search(Path(record['log']).read_text())
        if match:
            measurement['vram_per_layer'] = int(match.group(1))
    return record


def measure_log(path, output_ids):
    text = Path(path).read_text()
    timing = re.search(r'basalt generate: prompt ([0-9.]+) ms, (\d+) tokens in ([0-9.]+) ms', text)
    reads = re.search(r'TIER final: (\d+) experts read into the RAM tier', text)
    homes = re.search(r'expert homes of (\d+) per layer: main card (\d+), second card (\d+), RAM (\d+), file (\d+); main card copies (\d+)', text)
    ram = re.search(r'RAM expert tier ([0-9.]+) GiB \((\d+) of (\d+) experts per layer\) loaded in ([0-9.]+) s', text)
    vram = VRAM_RE.search(text)
    generated = int(timing.group(2)) if timing else len(output_ids)
    decode_ms = float(timing.group(3)) if timing else 0
    return {'tokens': generated, 'decode_ms': decode_ms, 'tok_s': 1000 * generated / decode_ms if decode_ms else 0,
            'prompt_ms': float(timing.group(1)) if timing else 0,
            'reads': int(reads.group(1)) if reads else 0,
            'token_sha256': hashlib.sha256(','.join(map(str, output_ids)).encode()).hexdigest(),
            'homes': {'total_per_layer': int(homes.group(1)), 'main': int(homes.group(2)), 'peer': int(homes.group(3)),
                      'ram': int(homes.group(4)), 'file': int(homes.group(5)), 'copies': int(homes.group(6))} if homes else None,
            'vram_per_layer': int(vram.group(1)) if vram else None,
            'ram': {'GiB': float(ram.group(1)), 'per_layer': int(ram.group(2)), 'load_s': float(ram.group(4))} if ram else None}


ENGINE_HASHES = {}


def reusable_record(previous, command, fallback_engine_hash, force):
    if not previous or previous.get('process_memory', {}).get('max_kib', {}).get('VmSwap', 0):
        return False
    if force or previous.get('status') != 'ok' or previous.get('command', [])[1:] != command[1:]:
        return False
    expected = previous.get('engine_sha256') or fallback_engine_hash
    engine = previous.get('engine_executable', previous['command'][0])
    if engine not in ENGINE_HASHES:
        with Path(engine).open('rb') as f:
            ENGINE_HASHES[engine] = hashlib.file_digest(f, 'sha256').hexdigest()
    if not expected or ENGINE_HASHES[engine] != expected:
        return False
    previous['engine_sha256'] = expected
    return True


def swap_guard_command(command, slug):
    unit = 'basalt-context-' + hashlib.sha256(slug.encode()).hexdigest()[:20]
    return ['/usr/bin/systemd-run', '--user', '--scope', '-p', 'MemorySwapMax=0', '--unit', unit, '--', *command]


def use_swap_guard(args, previous):
    if not getattr(args, 'swap_guard', False):
        return False
    return previous is None or previous.get('status') != 'ok' or bool(previous.get('swap_guard'))


def fixed_homes_flags(args):
    flags = []
    main_homes = getattr(args, 'main_homes', -1)
    if main_homes >= 0:
        flags += ['--diag-tier-homes', str(main_homes)]
    vram = getattr(args, 'diag_tier_vram', -1)
    if vram >= 0:
        flags += ['--diag-tier-vram', str(vram)]
    return flags


def policy_flags(args):
    policy = getattr(args, 'policy', 'lru')
    if policy == 'lru':
        return []
    flags = []
    if policy == 'package':
        flags = ['--diag-tier-package', args.policy_model]
    if getattr(args, 'guard', False):
        flags += ['--diag-tier-guard']
    return flags


def measure_router(record):
    parsed = router_scores.read_scores(record['router_trace'])
    parity = router_scores.compare_tier(parsed, record['trace'])
    return {'router_records': len(parsed['records']), 'router_capped': len(parsed['records']) == parsed['max_records'],
            'router_version': parsed['version'], 'router_context_dimensions': parsed['context_dimensions'],
            'router_bytes': parsed['bytes'], 'router_parity': parity,
            'router_valid': not parity.get('count_mismatch') and parity.get('selection_mismatches', 1) == 0}


class PrefixMismatch(Exception):
    pass


def group_boundary(task, turn):
    groups = task.get('turn_groups')
    if groups is None:
        return turn == 0
    if len(groups) != len(task['users']):
        raise ValueError('turn_groups must have one group per request')
    return turn == 0 or groups[turn] != groups[turn - 1]


def generated_turn(task, turn, messages, prefix, previous_output, decode):
    boundary = group_boundary(task, turn)
    if boundary:
        messages, prefix, previous_output = [], [], []
    if turn and not boundary:
        messages.append({'role': 'assistant', 'content': decode(previous_output)})
    messages.append({'role': 'user', 'content': task['users'][turn]})
    return messages, prefix, previous_output


def source_fixed_turn(task, turn):
    turns = task.get('turn_messages')
    if turns is None:
        return None
    if task.get('history_mode') != 'source_fixed' or len(turns) != len(task['users']):
        raise ValueError('source-fixed history must declare history_mode and one message list per user turn')
    messages = turns[turn]
    if not messages or any(message.get('role') not in ('system', 'user', 'assistant') or
                           not isinstance(message.get('content'), str) or not message['content'].strip()
                           for message in messages) or messages[-1]['role'] != 'user':
        raise ValueError('source-fixed history must contain nonempty system/user/assistant text and end with a user')
    tools_by_turn = task.get('tools_by_turn')
    tools = tools_by_turn[turn] if tools_by_turn is not None else task.get('tools')
    return messages, tools


def capture_multi_turn(args, task, record, tk, template, previous, previous_engine_hash, independent_turns=False):
    slug = task['id']
    trace_path = Path(record['trace'])
    log_path = Path(record['log'])
    output_path = Path(record['output'])
    stdout_path = log_path.with_suffix('.stdout.log')
    event_cap = max(200000, args.trace_events, args.max_new * len(task['users']) * 400)
    command = [args.engine, '--serve', '--model', args.model, '--spec', str(args.spec), '--diag-tier-frozen',
               '--resident-budget-gib', str(args.resident_budget_gib), '--ram-reserve-mib', str(args.ram_reserve_mib),
               '--expert-cache', str(args.expert_cache), '--vram-reserve-mib', str(args.vram_reserve_mib),
               '--max-context', str(args.max_context), '--ple-io', 'direct', '--diag-tier-trace', str(trace_path),
               '--diag-tier-trace-stride', str(args.trace_stride), '--diag-tier-trace-events', str(event_cap)]
    command += fixed_homes_flags(args)
    command += policy_flags(args)
    if args.router_scores:
        command += ['--diag-router-trace', record['router_trace'], '--diag-router-trace-limit', str(args.router_trace_limit)]
        if args.router_context:
            command += ['--diag-router-context', str(args.router_context)]
    command += ['--prompt-cache', '1', '--conversation-cache-mib', '0', '--expert-profile', args.profile]
    guarded = use_swap_guard(args, previous)
    if guarded:
        command = swap_guard_command(command, slug)
    package_sha256 = None
    if getattr(args, 'policy', 'lru') == 'package':
        from live_eval import package_hash
        package_sha256 = package_hash(args.policy_model)
        if previous and previous.get('policy_package_sha256') != package_sha256:
            previous = None
    if previous and previous.get('independent_turns', False) == independent_turns and \
            reusable_record(previous, command, previous_engine_hash, args.force) and \
            log_path.exists() and trace_path.exists() and output_path.exists() and \
            (not args.router_scores or Path(record['router_trace']).is_file()):
        return hydrate_vram(dict(previous))
    record.update({'command': command, 'engine_sha256': ENGINE_HASHES[args.engine],
                   'trace_event_cap': event_cap, 'conversation_disk_cache': False,
                   'independent_turns': independent_turns,
                   'history_mode': 'source_fixed' if task.get('turn_messages') is not None else 'independent' if independent_turns
                   else 'grouped' if task.get('turn_groups') is not None else 'generated',
                   'swap_guard': guarded, 'engine_executable': args.engine,
                   'policy_package_sha256': package_sha256})
    before = vmstat()
    started = time.time()
    proc = None
    monitor = None
    process_memory = None
    all_output = []
    previous_output = []
    turns = []
    messages = []
    prefix = []
    try:
        with log_path.open('w') as log, stdout_path.open('w') as stdout:
            proc = subprocess.Popen(command, cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                    text=True, bufsize=1, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
            monitor = ProcessMonitor(proc.pid)
            for line in proc.stdout:
                stdout.write(line)
                if line.startswith('READY'):
                    break
                if line.startswith('ERR'):
                    raise RuntimeError(line.strip())
            else:
                raise RuntimeError('engine exited before READY')
            for turn, user in enumerate(task['users']):
                fixed_turn = source_fixed_turn(task, turn)
                if fixed_turn is not None:
                    messages, turn_tools = fixed_turn
                    prefix = []
                elif independent_turns:
                    messages = [{'role': 'user', 'content': user}]
                    prefix = []
                    turn_tools = task.get('tools_by_turn', [None] * len(task['users']))[turn]
                else:
                    messages, prefix, previous_output = generated_turn(task, turn, messages, prefix, previous_output, tk.decode)
                    turn_tools = task.get('tools')
                rendered = template.render(messages, tools=turn_tools, enable_thinking=False)
                ids = tk.encode(rendered, parse_special=True)
                if ids[:len(prefix)] != prefix:
                    raise PrefixMismatch(f'{slug}: turn {turn + 1} does not extend the previous token prefix')
                prompt_path = Path(record['log']).parent.parent / 'prompts' / f'{slug}.turn{turn + 1}.ids'
                prompt_path.write_text(','.join(map(str, ids)) + '\n')
                proc.stdin.write(f'GEN {args.max_new} temperature=0 {",".join(map(str, ids))}\n')
                proc.stdin.flush()
                output_ids = []
                done = None
                for line in proc.stdout:
                    stdout.write(line)
                    if line.startswith('T '):
                        output_ids.append(int(line.split()[1]))
                    elif line.startswith('DONE'):
                        done = line.split()
                        break
                    elif line.startswith('ERR'):
                        raise RuntimeError(line.strip())
                if done is None:
                    raise RuntimeError('engine exited before DONE')
                if len(output_ids) != int(done[1]):
                    raise RuntimeError(f'{slug}: DONE count does not match emitted tokens')
                all_output.extend(output_ids)
                previous_output = output_ids
                prefix = ids + output_ids
                turn_output_path = output_path.with_suffix(f'.turn{turn + 1}.txt')
                turn_output_path.write_text(tk.decode(output_ids))
                turns.append({'turn': turn + 1, 'prompt': str(prompt_path), 'output': str(turn_output_path),
                              'token_sha256': hashlib.sha256(','.join(map(str, output_ids)).encode()).hexdigest(),
                              'prompt_tokens': len(ids), 'generated_tokens': len(output_ids),
                              'prompt_ms': float(done[3]), 'decode_ms': float(done[4]), 'finish': done[5],
                              'reused_tokens': int(done[8]), 'done': done[1:],
                              'conversation_group': task.get('turn_groups', [None] * len(task['users']))[turn]})
            proc.stdin.write('QUIT\n')
            proc.stdin.flush()
            result = proc.wait(timeout=120)
        output_path.write_text(tk.decode(all_output))
        measurement = measure_log(str(log_path), all_output)
        measurement['decode_ms'] = sum(t['decode_ms'] for t in turns)
        measurement['prompt_ms'] = sum(t['prompt_ms'] for t in turns)
        measurement['tok_s'] = 1000 * len(all_output) / measurement['decode_ms'] if measurement['decode_ms'] else 0
        record['measurement'] = measurement
        parsed = trace_model.read_trace(str(trace_path))
        record.update({'returncode': result, 'turns': turns, 'trace_events': len(parsed['events']),
                       'trace_capped': 'trace stopped at' in log_path.read_text(),
                       'status': 'ok' if result == 0 and len(turns) == len(task['users']) else 'failed'})
        if args.router_scores:
            record.update(measure_router(record))
            if not record['router_valid'] or (args.router_context and
                                              record['router_context_dimensions'] != args.router_context):
                record['status'] = 'failed'
    except PrefixMismatch as exc:
        record.update({'status': 'unsupported_prefix', 'error': str(exc)})
    except (OSError, RuntimeError, subprocess.TimeoutExpired, BrokenPipeError) as exc:
        record.update({'status': 'failed', 'error': str(exc)})
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            for pipe in (proc.stdin, proc.stdout):
                if pipe is not None:
                    pipe.close()
        if monitor is not None:
            process_memory = monitor.close()
    after = vmstat()
    record.update({'wall_s': time.time() - started, 'vmstat_before': before, 'vmstat_after': after,
                   'process_memory': process_memory,
                   'vmstat_delta': {key: after[key] - before[key] for key in before}})
    if process_memory and process_memory['max_kib']['VmSwap'] > 0:
        record.update({'status': 'failed', 'error': 'engine process used swap'})
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True)
    ap.add_argument('--tasks', required=True, help='tasks.jsonl from quality_suite/gen.py --prompts-only')
    ap.add_argument('--out', required=True)
    ap.add_argument('--profile', required=True, help='expert profile used by this pack')
    ap.add_argument('--engine', default=str(REPO / 'bin/basalt'))
    ap.add_argument('--resident-budget-gib', type=float, required=True)
    ap.add_argument('--ram-reserve-mib', type=int, required=True)
    ap.add_argument('--expert-cache', default='auto')
    ap.add_argument('--vram-reserve-mib', type=int, default=1024)
    ap.add_argument('--max-context', type=int, default=8192)
    ap.add_argument('--max-new', type=int, default=160)
    ap.add_argument('--spec', type=int, default=0)
    ap.add_argument('--trace-stride', type=int, default=1)
    ap.add_argument('--trace-events', type=int, default=65536, help='maximum events per task; raise explicitly for long generations')
    ap.add_argument('--router-scores', action='store_true', help='capture scalar raw router logits and selection bias')
    ap.add_argument('--router-trace-limit', type=int, default=65536)
    ap.add_argument('--router-context', type=int, choices=(0, 16, 32), default=0, help='bounded current-token normalized router-input projection')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--per-source', type=int, help='select a stable source-balanced prefix after assigning frozen task splits')
    ap.add_argument('--multi-turn', action='store_true', help='capture exact multi-turn continuations in one persistent engine per task')
    ap.add_argument('--policy', choices=('lru', 'package'), default='lru')
    ap.add_argument('--policy-model', help='policy package directory')
    ap.add_argument('--guard', action='store_true')
    ap.add_argument('--force', action='store_true', help='rerun selected completed tasks instead of using exact-command resume')
    ap.add_argument('--swap-guard', action='store_true', help='run new/failed captures in a user scope with MemorySwapMax=0')
    ap.add_argument('--main-homes', type=int, default=-1, help='fixed permanent main-card experts per layer; -1 is automatic')
    ap.add_argument('--keep-task-splits', action='store_true', help='preserve explicit whole-task train/validation/test labels in the input')
    args = ap.parse_args()
    if args.max_new < 1 or args.max_context < 2 or args.trace_stride < 1 or args.trace_events < 1 or args.router_trace_limit < 1 or args.resident_budget_gib <= 0 or args.ram_reserve_mib < 0:
        ap.error('max-new/context and memory/trace limits must be positive (RAM reserve may be zero only for diagnosis)')
    if args.main_homes < -1:
        ap.error('--main-homes must be nonnegative or -1 for automatic placement')
    if args.policy == 'package' and not args.policy_model:
        ap.error('--policy package needs --policy-model')
    if args.guard and args.policy != 'package':
        ap.error('--guard needs --policy package')
    if args.limit is not None and args.per_source is not None:
        ap.error('--limit and --per-source are mutually exclusive')
    if args.limit is not None and args.limit < 1 or args.per_source is not None and args.per_source < 1:
        ap.error('task limits must be positive')
    args.model = str(Path(args.model).resolve())
    args.tasks = str(Path(args.tasks).resolve())
    args.profile = str(Path(args.profile).resolve())
    args.engine = str(Path(args.engine).resolve())
    args.out = str(Path(args.out).resolve())
    if args.policy_model:
        args.policy_model = str(Path(args.policy_model).resolve())
    tasks = [json.loads(line) for line in Path(args.tasks).read_text().splitlines() if line.strip()]
    tasks = assign_splits(tasks, args.keep_task_splits)
    tasks = select_per_source(tasks, args.per_source)
    if args.limit is not None:
        tasks = tasks[:args.limit]
    out = Path(args.out)
    for name in ('prompts', 'outputs', 'logs', 'traces'):
        (out / name).mkdir(parents=True, exist_ok=True)
    if args.router_scores:
        (out / 'router').mkdir(parents=True, exist_ok=True)
    mf, tk, template = tokenizer_for(args.model)
    with Path(args.engine).open('rb') as f:
        engine_hash = hashlib.file_digest(f, 'sha256').hexdigest()
    ENGINE_HASHES[args.engine] = engine_hash
    manifest_path = out / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'tasks': []}
    previous_tasks = {t['id']: t for t in manifest['tasks']}
    previous_engine = manifest.get('engine_sha256')
    manifest.update({'status': 'running', 'model': args.model, 'model_id': mf.sections['meta'][2].hex(),
                     'profile': args.profile, 'engine_sha256': engine_hash,
                     'scope': ('Whole-task traces with prefix-checked multi-turn continuation' if args.multi_turn else
                               'Single-turn whole-task traces; multi-turn tasks are recorded as unsupported, not silently split'),
                     'common_flags': {'max_new': args.max_new, 'spec': args.spec, 'resident_budget_gib': args.resident_budget_gib,
                                      'ram_reserve_mib': args.ram_reserve_mib, 'expert_cache': args.expert_cache,
                                      'vram_reserve_mib': args.vram_reserve_mib, 'max_context': args.max_context,
                                      'trace_stride': args.trace_stride, 'trace_events': args.trace_events,
                                      'per_source': args.per_source,
                                      'main_homes': args.main_homes, 'keep_task_splits': args.keep_task_splits,
                                      'multi_turn': args.multi_turn, 'router_scores': args.router_scores,
                                      'router_trace_limit': args.router_trace_limit, 'router_context': args.router_context,
                                      'swap_guard': args.swap_guard, 'policy': args.policy,
                                      'policy_model': args.policy_model, 'guard': args.guard}})

    for index, task in enumerate(tasks, 1):
        slug = task['id']
        record = {**task, 'slug': slug, 'split': task['split'], 'status': 'pending'}
        prompt_path = out / 'prompts' / f'{slug}.txt'
        ids_path = out / 'prompts' / f'{slug}.ids'
        log_path = out / 'logs' / f'{slug}.log'
        trace_path = out / 'traces' / f'{slug}.bin'
        output_path = out / 'outputs' / f'{slug}.txt'
        record.update({'log': str(log_path), 'trace': str(trace_path), 'output': str(output_path), 'profile': args.profile})
        if args.router_scores:
            record['router_trace'] = str(out / 'router' / f'{slug}.bin')
        if not task.get('users'):
            record['status'] = 'invalid_no_user_prompt'
        elif len(task['users']) != 1 and not args.multi_turn:
            record['status'] = 'unsupported_multi_turn'
        if record['status'] != 'pending':
            manifest['tasks'] = [t for t in manifest['tasks'] if t['id'] != slug] + [record]
            manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
            print(f'[{index}/{len(tasks)}] {slug}: {record["status"]}', flush=True)
            continue
        if len(task['users']) > 1 or task.get('turn_messages') is not None or (args.router_scores and args.router_context):
            previous = previous_tasks.get(slug)
            record = capture_multi_turn(args, task, record, tk, template, previous, previous_engine)
            manifest['tasks'] = [t for t in manifest['tasks'] if t['id'] != slug] + [record]
            manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
            print(f'[{index}/{len(tasks)}] {slug}: {record["status"]}', flush=True)
            if record['status'] == 'failed':
                manifest['status'] = 'failed'
                manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
                raise SystemExit(1)
            continue
        user = task['users'][0]
        prompt_path.write_text(user + '\n')
        rendered = template.render([{'role': 'user', 'content': user}], tools=task.get('tools'), enable_thinking=False)
        ids = tk.encode(rendered, parse_special=True)
        if tk.decode(ids) != rendered:
            raise ValueError(f'{slug}: tokenizer round-trip failed')
        ids_path.write_text(','.join(map(str, ids)) + '\n')
        command = [args.engine, '--model', args.model, '--tokens-file', str(ids_path), '--max-new', str(args.max_new),
                   '--spec', str(args.spec), '--diag-tier-frozen', '--resident-budget-gib', str(args.resident_budget_gib),
                   '--ram-reserve-mib', str(args.ram_reserve_mib), '--expert-cache', str(args.expert_cache),
                   '--vram-reserve-mib', str(args.vram_reserve_mib), '--max-context', str(args.max_context),
                   '--ple-io', 'direct', '--diag-tier-trace', str(trace_path),
                   '--diag-tier-trace-stride', str(args.trace_stride)]
        command += fixed_homes_flags(args)
        command += policy_flags(args)
        if args.trace_events != 65536:
            command += ['--diag-tier-trace-events', str(args.trace_events)]
        if args.router_scores:
            command += ['--diag-router-trace', record['router_trace'], '--diag-router-trace-limit', str(args.router_trace_limit)]
        if args.profile:
            command += ['--expert-profile', args.profile]
        previous = previous_tasks.get(slug)
        if use_swap_guard(args, previous):
            command = swap_guard_command(command, slug)
        record.update({'command': command, 'prompt_tokens': len(ids), 'engine_sha256': engine_hash,
                       'swap_guard': use_swap_guard(args, previous), 'engine_executable': args.engine})
        if reusable_record(previous, command, previous_engine, args.force) and \
                log_path.exists() and trace_path.exists() and output_path.exists() and \
            (not args.router_scores or Path(record['router_trace']).is_file()):
            manifest['tasks'] = [t for t in manifest['tasks'] if t['id'] != slug] + [hydrate_vram(previous)]
            manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
            print(f'[{index}/{len(tasks)}] {slug}: already complete', flush=True)
            continue
        print(f'[{index}/{len(tasks)}] {slug}: {task["source"]}', flush=True)
        before = vmstat()
        started = time.time()
        with log_path.open('w') as log:
            result = run_engine(command, log)
        after = vmstat()
        record.update({'returncode': result.returncode, 'wall_s': time.time() - started,
                       'vmstat_before': before, 'vmstat_after': after, 'timed_out': result.timed_out,
                       'process_memory': result.process_memory,
                       'vmstat_delta': {key: after[key] - before[key] for key in before}})
        record['status'] = 'ok' if result.returncode == 0 and trace_path.exists() and not result.process_memory['max_kib']['VmSwap'] else 'failed'
        if result.process_memory['max_kib']['VmSwap']:
            record['error'] = 'engine process used swap'
        if result.returncode == 0:
            output_ids = [int(x.split()[1]) for x in log_path.read_text().splitlines() if x.startswith('T ') and x.split()[1].isdigit()]
            output_path.write_text(tk.decode(output_ids))
            record['measurement'] = measure_log(log_path, output_ids)
            parsed = trace_model.read_trace(str(trace_path))
            record['trace_events'] = len(parsed['events'])
            sizes = parsed['sizes']
            if sizes and all(size == sizes[0] for size in sizes):
                record['measurement']['read_GiB'] = record['measurement']['reads'] * sizes[0] / 2**30
            record['trace_capped'] = 'trace stopped at' in log_path.read_text()
            if args.router_scores:
                record.update(measure_router(record))
                if not record['router_valid'] or (args.router_context and
                                              record['router_context_dimensions'] != args.router_context):
                    record['status'] = 'failed'
        manifest['tasks'] = [t for t in manifest['tasks'] if t['id'] != slug] + [record]
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        print(f'  {record["status"]}: {record["wall_s"]:.1f}s, {record.get("trace_events", 0)} events', flush=True)
        if record['status'] != 'ok':
            manifest['status'] = 'failed'
            manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
            raise SystemExit(1)
    manifest['status'] = 'complete'
    manifest['completed_at_unix'] = time.time()
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print('CAPTURE_DONE', manifest_path, flush=True)


if __name__ == '__main__':
    main()
