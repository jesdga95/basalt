#!/usr/bin/env python3
"""Replay tiny recurrent eviction and bounded preload policies without changing generation.

Timing is an offline estimate from causal history and training-trace disk costs, not a substitute for live ABBA.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np

import sequence_data
import trace_model
import train as baseline


SCORE_HORIZONS = (1, 4, 16, 64)


class HardwareModel:
    def __init__(self, records):
        by_count = {}
        batches = []
        for record in records:
            sequence = sequence_data.read_sequence(record['trace'])
            valid = (sequence['read_start_ns'] > 0) & (sequence['read_done_ns'] > 0) & (sequence['read_count'] > 0)
            for count, nbytes, start, done in zip(sequence['read_count'][valid], sequence['read_bytes'][valid],
                                                  sequence['read_start_ns'][valid], sequence['read_done_ns'][valid]):
                latency = int(done) - int(start)
                by_count.setdefault(int(count), []).append(latency)
                batches.append((int(nbytes), latency))
        if not batches:
            raise ValueError('hardware calibration needs completed read batches')
        x = np.asarray([b for b, _ in batches], dtype=np.float64)
        y = np.asarray([t for _, t in batches], dtype=np.float64)
        design = np.column_stack((np.ones(len(x)), x))
        self.intercept, self.per_byte = np.linalg.lstsq(design, y, rcond=None)[0]
        self.intercept = max(float(self.intercept), 0.0)
        self.per_byte = max(float(self.per_byte), 0.0)
        self.by_count = {count: float(np.median(values)) for count, values in by_count.items()}
        self.report = {'read_batches': len(batches), 'median_latency_ns_by_count': self.by_count,
                       'fallback_intercept_ns': self.intercept, 'fallback_ns_per_byte': self.per_byte}

    def estimate_ns(self, count, nbytes):
        if count in self.by_count:
            return self.by_count[count]
        return self.intercept + self.per_byte * nbytes


def load_model(path):
    import recurrent
    checkpoint = recurrent.torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('uses_context', False):
        model = recurrent.ContextRecurrentPolicy(checkpoint['layers'], checkpoint['experts'], checkpoint['context_dimensions'],
                                                 checkpoint['prompt_dimensions'], checkpoint['width'], checkpoint['hidden'])
        import capture
        manifest = json.loads((Path(checkpoint['config']['corpus']) / 'manifest.json').read_text())
        _, model._tokenizer, _ = capture.tokenizer_for(manifest['model'])
    elif checkpoint.get('uses_scores', False):
        model = recurrent.ScoreRecurrentPolicy(checkpoint['layers'], checkpoint['experts'], checkpoint['width'], checkpoint['hidden'],
                                               checkpoint.get('router_feature_mode', 'biased'))
    else:
        model = recurrent.TinyRecurrentPolicy(checkpoint['layers'], checkpoint['experts'], checkpoint['width'], checkpoint['hidden'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model


def predict(model, record, include_timing=False):
    import recurrent
    sequence = sequence_data.read_sequence(record['trace'])
    if record.get('router_valid') and record.get('turns'):
        sequence, _, _, _ = recurrent.router_scores.dense_scores(record, sequence)
    ids = recurrent.torch.from_numpy(sequence['expert_ids'].astype(np.int64)).unsqueeze(0)
    resets = recurrent.torch.from_numpy(sequence['reset_before']).unsqueeze(0)
    score_input = recurrent.score_inputs(record, sequence) if model.uses_scores else (None, None)
    if model.uses_context:
        sequence, projected, prompt = recurrent.context_inputs(record, sequence, model._tokenizer)
        context_input = (projected, prompt)
    else:
        context_input = (None, None)
    with recurrent.torch.no_grad():
        started = time.perf_counter_ns()
        output = model(ids, True, resets, *score_input, *context_input)
        elapsed = time.perf_counter_ns() - started
    probabilities = {name: output[name].sigmoid()[0].numpy() for name in ('next_layer', 'next_token', 'reuse')}
    return (sequence, probabilities, elapsed) if include_timing else (sequence, probabilities)


def measure_model(model, record, repetitions=3):
    import recurrent
    sequence, ids, _, _, resets, _ = recurrent.load_task(record)
    scores = recurrent.score_inputs(record, sequence) if model.uses_scores else (None, None)
    if model.uses_context:
        _, projected, prompt = recurrent.context_inputs(record, sequence, model._tokenizer)
        context = (projected, prompt)
    else:
        context = (None, None)
    inputs = (*scores, *context)
    with recurrent.torch.no_grad():
        model(ids, True, resets, *inputs)
        durations = []
        for _ in range(repetitions):
            started = time.perf_counter_ns()
            model(ids, True, resets, *inputs)
            durations.append(time.perf_counter_ns() - started)
    count = len(sequence['tokens']) * sequence['layers']
    per_layer = [duration / count for duration in durations]
    return {'scope': 'Actual CPU PyTorch forward time, excluding feature loading; not an integrated C++ runtime measurement',
            'record': record['id'], 'repetitions': repetitions, 'token_layers': count,
            'duration_ns': durations, 'ns_per_token_layer': per_layer,
            'median_ns_per_token_layer': float(statistics.median(per_layer))}


def eviction_scores(probabilities, axis, horizons=SCORE_HORIZONS):
    horizons = tuple(horizons)
    p = np.maximum.accumulate(np.asarray(probabilities, dtype=np.float64), axis=axis)
    if p.shape[axis] != len(horizons) or horizons[:4] != SCORE_HORIZONS or \
            any(b <= a for a, b in zip(horizons, horizons[1:])):
        raise ValueError('reuse probabilities and scoring horizons differ')
    if horizons == SCORE_HORIZONS:
        p0, p1, p2, p3 = (np.take(p, i, axis=axis) for i in range(4))
        expected = 256 - 3 * p0 - 12 * p1 - 48 * p2 - 192 * p3
    else:
        weights = np.diff(np.asarray(horizons + (4 * horizons[-1],), dtype=np.float64))
        shape = [1] * p.ndim
        shape[axis] = len(horizons)
        expected = 4 * horizons[-1] - np.sum(p * weights.reshape(shape), axis=axis)
    return 1.0 / np.maximum(expected, 1e-6)


def keep_values(probabilities, candidates, sizes, hardware, horizons=SCORE_HORIZONS):
    cost = np.asarray([hardware.estimate_ns(1, int(sizes[e])) for e in candidates])
    reuse = probabilities[:, candidates].T[:, :len(horizons)]
    return cost * eviction_scores(reuse, 1, horizons)


def candidate_values(probabilities, token, layer, eligible, sizes, hardware, horizons=SCORE_HORIZONS):
    candidates = np.asarray(eligible, dtype=np.int64)
    cost = np.asarray([hardware.estimate_ns(1, int(sizes[e])) for e in candidates])
    if 'candidate_reuse' in probabilities:
        reuse = probabilities['candidate_reuse'](token, layer, candidates)[:len(horizons)]
        return cost * eviction_scores(reuse, 0, horizons)
    reuse = probabilities['reuse'][token, layer][:, candidates].T[:, :len(horizons)]
    return cost * eviction_scores(reuse, 1, horizons)


def replay(record, hardware, predictions=None, eviction_policy='lru', prefetch='none', top_k=1, threshold=0.0,
           lead_margin=1.0, max_per_token=8, layer_overhead_ns=0, profile_path=None, score_horizons=SCORE_HORIZONS):
    sequence = sequence_data.read_sequence(record['trace']) if predictions is None else predictions[0]
    probabilities = predictions[1] if predictions is not None else None
    if probabilities and 'candidate_reuse' in probabilities and prefetch != 'none':
        raise ValueError('on-demand online candidate scoring currently supports eviction only')
    profile_path = record.get('profile') or profile_path
    rank = trace_model.read_profile(profile_path, sequence['layers'], sequence['experts'])
    main = record['measurement']['homes']['main']
    capacity = record['measurement']['homes']['ram']
    configured_vram = record['measurement'].get('vram_per_layer')
    vram_count = 15 if configured_vram is None else int(configured_vram)
    active_vram = sequence_data.active_vram_tokens(sequence, vram_count)
    layers, experts = sequence['layers'], sequence['experts']
    sizes = sequence['expert_sizes']
    gpu = [set(row[:vram_count]) for row in rank]
    ram = [set(row[main:main + capacity]) for row in rank]
    stamps = []
    for layer in range(layers):
        stamp = {e: 0 for e in ram[layer]}
        for r in range(main, vram_count):
            e = rank[layer][r]
            if e in ram[layer]:
                stamp[e] = r - main + 1
        stamps.append(stamp)
    ready = [{} for _ in range(layers)]
    lead_history = {'next-layer': [[] for _ in range(layers)], 'next-token': [[] for _ in range(layers)]}
    tick = vram_count - main
    disk_free = [0]
    stats = dict.fromkeys(('lookups', 'demand_reads', 'speculative_reads', 'prefetch_hits', 'late_prefetches',
                           'on_time_prefetches', 'evictions', 'late_wait_ns', 'speculative_bytes', 'demand_bytes',
                           'demand_batches', 'speculative_batches', 'estimated_read_ns'), 0)

    def victim(layer, busy, now):
        eligible = [e for e in ram[layer] if e not in busy and ready[layer].get(e, 0) <= now]
        if not eligible:
            return None
        if eviction_policy == 'lru':
            return min(eligible, key=lambda e: (stamps[layer].get(e, 0), e))
        values = candidate_values(probabilities, current_t, layer, eligible, sizes[layer], hardware, score_horizons)
        return eligible[int(np.argmin(values))]

    def evict(layer, incoming, busy, now, speculative):
        nonlocal stats
        old = victim(layer, busy, now)
        if old is None:
            return False
        ram[layer].remove(old)
        ready[layer].pop(old, None)
        ram[layer].add(incoming)
        stamps[layer][incoming] = 0 if speculative else tick
        stats['evictions'] += 1
        return True

    def schedule(layer, target_layer, mode, now, target_ns, budget):
        if not budget or not lead_history[mode][layer]:
            return 0
        lead = statistics.median(lead_history[mode][layer])
        if lead <= 0:
            return 0
        probs = probabilities['next_layer'][current_t, layer] if mode == 'next-layer' else probabilities['next_token'][current_t, layer]
        target_busy = current if target_layer == layer else set()
        chosen = []
        for e in np.argsort(-probs):
            expert = int(e)
            if probs[e] < threshold or len(chosen) >= min(top_k, budget):
                break
            if expert in gpu[target_layer] or expert in ram[target_layer] or expert in target_busy:
                continue
            chosen.append(expert)
        if not chosen:
            return 0
        nbytes = sum(int(sizes[target_layer][e]) for e in chosen)
        latency = hardware.estimate_ns(len(chosen), nbytes) * lead_margin
        if latency + layer_overhead_ns > lead:
            return 0
        accepted = []
        for e in chosen:
            if evict(target_layer, e, target_busy | set(chosen), now, True):
                accepted.append(e)
        if not accepted:
            return 0
        nbytes = sum(int(sizes[target_layer][e]) for e in accepted)
        latency = hardware.estimate_ns(len(accepted), nbytes) * lead_margin
        ready_at = max(now + layer_overhead_ns, disk_free[0]) + latency
        disk_free[0] = ready_at
        for e in accepted:
            ready[target_layer][e] = ready_at
        count = len(accepted)
        stats['speculative_reads'] += count
        stats['speculative_bytes'] += nbytes
        stats['speculative_batches'] += 1
        stats['estimated_read_ns'] += latency
        stats['on_time_prefetches'] += sum(ready_at <= target_ns for _ in accepted)
        return count

    tokens = len(sequence['tokens'])
    for current_t in range(tokens):
        current_vram = int(active_vram[current_t])
        if current_vram != vram_count:
            vram_count = current_vram
            gpu = [set(row[:vram_count]) for row in rank]
        token_budget = max_per_token
        for layer in range(layers):
            now = int(sequence['lookup_ns'][current_t, layer])
            ids = [int(e) for e in sequence['expert_ids'][current_t, layer] if e >= 0]
            current = set(ids)
            if layer + 1 < layers and current_t > 0:
                previous = int(sequence['lookup_ns'][current_t - 1, layer + 1]) - int(sequence['lookup_ns'][current_t - 1, layer])
                if previous > 0:
                    lead_history['next-layer'][layer].append(previous)
                    lead_history['next-layer'][layer] = lead_history['next-layer'][layer][-4:]
            if current_t > 0 and not sequence['reset_before'][current_t]:
                previous = now - int(sequence['lookup_ns'][current_t - 1, layer])
                if previous > 0:
                    lead_history['next-token'][layer].append(previous)
                    lead_history['next-token'][layer] = lead_history['next-token'][layer][-4:]
            misses_before = stats['demand_reads']
            bytes_before = stats['demand_bytes']
            for e in ids:
                tick += 1
                if e in gpu[layer]:
                    if e in ram[layer]:
                        stamps[layer][e] = tick
                    continue
                stats['lookups'] += 1
                if e in ram[layer]:
                    ready_at = ready[layer].get(e, 0)
                    if ready_at > now:
                        stats['late_prefetches'] += 1
                        stats['late_wait_ns'] += ready_at - now
                    elif ready_at:
                        stats['prefetch_hits'] += 1
                    ready[layer].pop(e, None)
                    stamps[layer][e] = tick
                    continue
                stats['demand_reads'] += 1
                stats['demand_bytes'] += int(sizes[layer][e])
                evict(layer, e, current, now, False)
            batch_count = stats['demand_reads'] - misses_before
            if batch_count:
                batch_bytes = stats['demand_bytes'] - bytes_before
                stats['demand_batches'] += 1
                stats['estimated_read_ns'] += hardware.estimate_ns(batch_count, batch_bytes)
            if prefetch in ('next-layer', 'both') and layer + 1 < layers:
                used = schedule(layer, layer + 1, 'next-layer', now,
                                int(sequence['lookup_ns'][current_t, layer + 1]), token_budget)
                token_budget -= used
            if prefetch in ('next-token', 'both') and current_t + 1 < tokens:
                used = schedule(layer, layer, 'next-token', now,
                                int(sequence['lookup_ns'][current_t + 1, layer]), token_budget)
                token_budget -= used
    stats['total_reads'] = stats['demand_reads'] + stats['speculative_reads']
    stats['total_batches'] = stats['demand_batches'] + stats['speculative_batches']
    stats['unused_prefetches'] = stats['speculative_reads'] - stats['prefetch_hits'] - stats['late_prefetches']
    stats['model_overhead_ns'] = tokens * layers * layer_overhead_ns
    return stats


def logistic_model(path):
    document = json.loads(Path(path).read_text())
    return baseline.Logistic(np.asarray(document['mean']), np.asarray(document['std']),
                             np.asarray(document['weight']), float(document['bias']))


def total(rows):
    keys = rows[0].keys()
    return {key: sum(row[key] for row in rows) for key in keys}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--model', required=True, help='recurrent checkpoint .pt')
    ap.add_argument('--profile', help='profile override for older manifests')
    ap.add_argument('--learned-model', help='current logistic model JSON for a baseline')
    ap.add_argument('--oracle', action='store_true', help='include offline Belady future-knowledge eviction')
    ap.add_argument('--split', choices=('train', 'validation', 'test'), default='validation')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--eviction', choices=('lru', 'recurrent'), default='recurrent')
    ap.add_argument('--prefetch', choices=('none', 'next-layer', 'next-token', 'both'), default='none')
    ap.add_argument('--top-k', type=int, default=1)
    ap.add_argument('--threshold', type=float, default=0.0)
    ap.add_argument('--lead-margin', type=float, default=1.0)
    ap.add_argument('--max-prefetch-per-token', type=int, default=8)
    ap.add_argument('--layer-overhead-ns', type=int, default=0)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    if args.top_k < 1 or args.max_prefetch_per_token < 0 or args.lead_margin < 0 or args.layer_overhead_ns < 0:
        ap.error('top-k, prefetch budget, lead margin, and overhead must be nonnegative (top-k at least one)')
    manifest_raw = (Path(args.corpus) / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_raw)
    records = [t for t in manifest['tasks'] if t['status'] == 'ok' and t['split'] == args.split]
    if args.limit:
        records = records[:args.limit]
    if not records:
        ap.error('no completed tasks in the requested split')
    for record in manifest['tasks']:
        if not record.get('profile') and args.profile:
            record['profile'] = str(Path(args.profile).resolve())
    hardware_records = [t for t in manifest['tasks'] if t['status'] == 'ok' and t['split'] == 'train']
    hardware = HardwareModel(hardware_records)
    model = load_model(args.model)
    learned = logistic_model(args.learned_model) if args.learned_model else None
    rows = []
    for index, record in enumerate(records, 1):
        predictions = predict(model, record)
        lru = replay(record, hardware)
        candidate = replay(record, hardware, predictions, args.eviction, args.prefetch, args.top_k, args.threshold,
                           args.lead_margin, args.max_prefetch_per_token, args.layer_overhead_ns)
        row = {'id': baseline.task_slug(record), 'lru': lru, 'candidate': candidate}
        if learned:
            result = baseline.replay(record, learned)
            row['learned'] = {'lookups': result['lookups'], 'demand_reads': result['misses'],
                              'total_reads': result['misses'], 'speculative_reads': 0}
        if args.oracle:
            result = baseline.oracle(record)
            row['belady'] = {'lookups': result['lookups'], 'demand_reads': result['misses'],
                             'total_reads': result['misses'], 'speculative_reads': 0}
        rows.append(row)
        print(f'{index}/{len(records)} {row["id"]}: LRU {lru["demand_reads"]}, candidate demand {candidate["demand_reads"]}, '
              f'total {candidate["total_reads"]}, prefetch hits {candidate["prefetch_hits"]}, late {candidate["late_prefetches"]}', flush=True)
    report = {'scope': 'Offline replay with estimated timing; live output identity and ABBA are still required',
              'corpus_manifest_sha256': hashlib.sha256(manifest_raw).hexdigest(),
              'config': vars(args), 'hardware': hardware.report, 'rows': rows,
              'total': {'lru': total([r['lru'] for r in rows]), 'candidate': total([r['candidate'] for r in rows])}}
    if learned:
        report['total']['learned'] = total([r['learned'] for r in rows])
    if args.oracle:
        report['total']['belady'] = total([r['belady'] for r in rows])
    lru_reads = report['total']['lru']['demand_reads']
    candidate = report['total']['candidate']
    report['demand_read_reduction_pct'] = 100 * (1 - candidate['demand_reads'] / max(lru_reads, 1))
    report['total_read_change_pct'] = 100 * (candidate['total_reads'] / max(lru_reads, 1) - 1)
    Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'total': report['total'], 'demand_read_reduction_pct': report['demand_read_reduction_pct'],
                      'total_read_change_pct': report['total_read_change_pct']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
