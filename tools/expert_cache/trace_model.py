#!/usr/bin/env python3
import argparse
import collections
import json
import math
import statistics
import struct

HEADER = struct.Struct('<8sIIiiiiQ')
EVENT = struct.Struct('<QQQIiiiIIIIQQ')
KIND = {1: 'begin', 2: 'lookup', 3: 'read_start', 4: 'read_done', 5: 'boundary', 6: 'reset', 7: 'init'}
HOME = {0: 'vram', 1: 'peer', 2: 'ram', 3: 'file'}


def read_trace(path):
    with open(path, 'rb') as f:
        raw = f.read()
    if len(raw) < HEADER.size:
        raise ValueError('short trace')
    magic, version, event_bytes, layers, experts, layer_lo, reserved, header_bytes = HEADER.unpack_from(raw)
    if magic != b'BSTIER01' or version != 1 or event_bytes != EVENT.size:
        raise ValueError('unsupported trace')
    if header_bytes != HEADER.size + layers * 8 or header_bytes > len(raw):
        raise ValueError('bad header')
    sizes = list(struct.unpack_from(f'<{layers}Q', raw, HEADER.size))
    if (len(raw) - header_bytes) % EVENT.size:
        raise ValueError('truncated event')
    events = []
    for at in range(header_bytes, len(raw), EVENT.size):
        values = EVENT.unpack_from(raw, at)
        event = dict(zip(('sequence', 'token', 'time_ns', 'kind', 'layer', 'expert', 'victim', 'before', 'after',
                          'flags', 'count', 'bytes', 'wait_ns'), values))
        event['kind_name'] = KIND[event['kind']] if event['kind'] in KIND else str(event['kind'])
        event['layer'] += layer_lo
        events.append(event)
    return {'layers': layers + layer_lo, 'local_layers': layers, 'experts': experts, 'sizes': sizes,
            'events': events, 'bytes': len(raw)}


def windows(trace):
    out = []
    current = None
    skip = False
    for e in trace['events']:
        if e['kind'] == 1:
            skip = e['count'] != 1
            current = None
            if skip:
                continue
            current = {'token': e['token'], 'rows': e['count'], 'layers': collections.defaultdict(list), 'time_ns': e['time_ns']}
            out.append(current)
        elif e['kind'] == 2:
            if skip:
                continue
            if current is None:
                current = {'token': e['token'], 'rows': 1, 'layers': collections.defaultdict(list), 'time_ns': e['time_ns']}
                out.append(current)
            current['layers'][e['layer']].append(e)
    return out


def percentile(values, q):
    if not values:
        return 0
    values = sorted(values)
    return values[min(len(values) - 1, math.floor(q * (len(values) - 1)))]


def summary(trace):
    ev = trace['events']
    look = [e for e in ev if e['kind'] == 2 and e['expert'] >= 0]
    starts = [e for e in ev if e['kind'] == 3]
    done = [e for e in ev if e['kind'] == 4]
    by_layer = collections.defaultdict(lambda: collections.Counter())
    seen = collections.defaultdict(set)
    for e in look:
        by_layer[e['layer']][HOME.get(e['before'], str(e['before']))] += 1
        by_layer[e['layer']]['lookups'] += 1
        by_layer[e['layer']]['demand_reads'] += bool(e['flags'] & 1)
        seen[e['layer']].add(e['expert'])
    layers = []
    for layer in sorted(by_layer):
        c = by_layer[layer]
        n = c['lookups']
        layers.append({'layer': layer, 'lookups': n, 'unique': len(seen[layer]),
                       'vram_pct': 100 * c['vram'] / n, 'ram_pct': 100 * c['ram'] / n,
                       'file_pct': 100 * c['file'] / n, 'reads': c['demand_reads']})
    reuse = collections.defaultdict(list)
    last = {}
    for e in look:
        key = (e['layer'], e['expert'])
        if key in last:
            reuse[e['layer']].append(e['token'] - last[key])
        last[key] = e['token']
    all_reuse = [x for values in reuse.values() for x in values]
    waits = [e['wait_ns'] / 1e6 for e in done]
    read_gib = sum(e['bytes'] for e in starts) / 2**30
    return {
        'trace_MiB': trace['bytes'] / 2**20, 'windows': len(windows(trace)), 'lookups': len(look),
        'read_batches': len(starts), 'read_GiB': read_gib,
        'wait_ms_mean': statistics.fmean(waits) if waits else 0, 'wait_ms_p50': percentile(waits, .5),
        'wait_ms_p95': percentile(waits, .95),
        'reuse_tokens_p50': percentile(all_reuse, .5), 'reuse_tokens_p95': percentile(all_reuse, .95),
        'reuse_tokens_p99': percentile(all_reuse, .99), 'layers': layers,
    }


def replay(trace, capacity, gpu_ranks=15, main_homes=3, profile=None, policy='lru', period=256, margin=0,
           recency_weight=0.0, recency_half_life=64.0):
    """Replay a frozen GPU tier. Profile supplies the initial per-layer RAM order, hottest first."""
    ws = windows(trace)
    if not ws:
        return {}
    nl, ne = trace['layers'], trace['experts']
    if not any(e['kind'] == 2 and e['before'] == 0 for e in trace['events']):
        gpu_ranks = 0
    if profile is None:
        rank = [list(range(ne)) for _ in range(nl)]
    else:
        rank = read_profile(profile, nl, ne)
    ram = []
    stamps = []
    heat = []
    for layer in range(nl):
        initial = set(rank[layer][main_homes:main_homes + capacity])
        ram.append(initial)
        layer_stamps = {e: 0 for e in initial}
        for r in range(main_homes, gpu_ranks):
            e = rank[layer][r]
            if e in initial:
                layer_stamps[e] = r - main_homes + 1
        stamps.append(layer_stamps)
        heat.append([0.0] * ne)
    gpu = [set(rank[layer][:gpu_ranks]) for layer in range(nl)]
    misses = 0
    lookups = 0
    evictions = 0
    last_period = 0
    tick = max(0, gpu_ranks - main_homes)
    misses_by_layer = [0] * nl
    for w in ws:
        token = w['token']
        current_period = token // period
        if current_period != last_period:
            for layer in range(nl):
                heat[layer] = [x * .5 for x in heat[layer]]
            last_period = current_period
        for layer in sorted(w['layers']):
            ids = []
            seen = set()
            busy = {event['expert'] for event in w['layers'][layer] if 0 <= event['expert'] < ne}
            for event in w['layers'][layer]:
                e = event['expert']
                tick += 1
                if e < 0 or e >= ne or e in seen:
                    continue
                seen.add(e)
                if e in ram[layer]:
                    stamps[layer][e] = tick
                if policy not in ('window-cpu', 'blend-cpu') or e not in gpu[layer]:
                    heat[layer][e] += 1
                if e in gpu[layer]:
                    continue
                ids.append(e)
                lookups += 1
                if e not in ram[layer]:
                    misses += 1
                    misses_by_layer[layer] += 1
                    eligible = [x for x in ram[layer] if x not in busy]
                    if eligible:
                        if policy == 'lru':
                            victim = min(eligible, key=lambda x: (stamps[layer][x], x))
                        elif policy == 'blend-cpu':
                            victim = min(eligible, key=lambda x: (heat[layer][x] + recency_weight *
                                         2 ** (-(tick - stamps[layer][x]) / recency_half_life), stamps[layer][x], x))
                        else:
                            victim = min(eligible, key=lambda x: (heat[layer][x], stamps[layer][x], x))
                        if margin and heat[layer][e] + margin < heat[layer][victim]:
                            # The trace replay counts the unavoidable read but does not retain a rejected admission.
                            pass
                        else:
                            ram[layer].remove(victim)
                            ram[layer].add(e)
                            stamps[layer][e] = tick
                            evictions += 1
    return {'policy': policy, 'period': period, 'margin': margin, 'recency_weight': recency_weight,
            'recency_half_life': recency_half_life, 'capacity': capacity, 'lookups': lookups,
            'misses': misses, 'miss_pct': 100 * misses / max(lookups, 1), 'evictions': evictions,
            'read_GiB': misses * trace['sizes'][0] / 2**30, 'misses_by_layer': misses_by_layer}


def read_profile(path, layers, experts):
    with open(path, 'rb') as f:
        raw = f.read()
    version, nl, ne, slots, n = struct.unpack_from('<5I', raw)
    if nl != layers or ne != experts or n != layers * experts:
        raise ValueError('profile geometry mismatch')
    pairs = struct.unpack_from(f'<{2 * n}H', raw, 20)
    rank = [[] for _ in range(layers)]
    for i in range(n):
        rank[pairs[2 * i]].append(pairs[2 * i + 1])
    if any(len(row) != experts for row in rank):
        raise ValueError('incomplete profile')
    return rank


def train_predictors(ws, end, file_only=False):
    freq = collections.defaultdict(collections.Counter)
    next_layer = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    same_layer = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    previous_by_layer = {}
    for w in ws[:end]:
        sets = {l: [e['expert'] for e in events if e['expert'] >= 0] for l, events in w['layers'].items()}
        targets = {l: [e['expert'] for e in events if e['expert'] >= 0 and (not file_only or e['before'] == 3)]
                   for l, events in w['layers'].items()}
        for layer, ids in sets.items():
            freq[layer].update(targets[layer])
            if layer + 1 in sets:
                for a in ids:
                    next_layer[layer][a].update(targets[layer + 1])
            if layer in previous_by_layer:
                for a in previous_by_layer[layer]:
                    same_layer[layer][a].update(targets[layer])
            previous_by_layer[layer] = ids
    return freq, next_layer, same_layer


def predict_scores(ids, layer, freq, transitions, alpha):
    scores = {e: float(n) for e, n in freq[layer].items()}
    for a in ids:
        for e, n in transitions.get(layer, {}).get(a, {}).items():
            scores[e] = scores.get(e, 0.0) + alpha * n
    return scores


def predictor_metrics(ws, begin, end, transitions, freq, alpha=1.0, same=False, initial=None):
    result = {}
    resident = [set(x) for x in initial] if initial is not None else None
    previous_by_layer = {}
    # Warm the same-layer predictor's previous sets without scoring the training interval.
    for w in ws[:begin]:
        previous_by_layer = {l: [e['expert'] for e in events] for l, events in w['layers'].items()}
    for k in (1, 2, 4, 8):
        predicted = actual = hits = file_actual = file_hits = 0
        for w in ws[begin:end]:
            sets = {l: [e['expert'] for e in events if e['expert'] >= 0] for l, events in w['layers'].items()}
            file_sets = {l: [e['expert'] for e in events if e['before'] == 3] for l, events in w['layers'].items()}
            for layer, ids in sets.items():
                target = layer if same else layer + 1
                if target in sets:
                    source = previous_by_layer.get(layer, []) if same else ids
                    scores = predict_scores(source, target, freq, transitions, alpha)
                    if resident is not None:
                        scores = {e: score for e, score in scores.items() if e not in resident[target]}
                    chosen = set(sorted(scores, key=lambda e: scores[e], reverse=True)[:k])
                    expected = set(sets[target])
                    files = set(file_sets[target])
                    predicted += len(chosen)
                    actual += len(expected)
                    hits += len(chosen & expected)
                    file_actual += len(files)
                    file_hits += len(chosen & files)
                if resident is not None:
                    for event in w['layers'][layer]:
                        if event['victim'] >= 0:
                            resident[layer].discard(event['victim'])
                        if event['before'] == 3 and event['after'] == 2:
                            resident[layer].add(event['expert'])
            previous_by_layer = sets
        result[f'top{k}'] = {'predictions': predicted, 'actual': actual, 'hits': hits,
                             'precision_pct': 100 * hits / max(predicted, 1), 'recall_pct': 100 * hits / max(actual, 1),
                             'file_precision_pct': 100 * file_hits / max(predicted, 1),
                             'file_recall_pct': 100 * file_hits / max(file_actual, 1), 'file_hits': file_hits,
                             'file_total': file_actual}
    return result


def lead_time(trace):
    by_window = collections.defaultdict(lambda: collections.defaultdict(list))
    reads = {}
    for e in trace['events']:
        if e['kind'] == 2:
            by_window[e['token']][e['layer']].append(e)
        elif e['kind'] == 3:
            reads[(e['token'], e['layer'])] = e
    eligible = []
    covered = []
    for (token, layer), read in reads.items():
        previous = by_window.get(token, {}).get(layer - 1)
        current = by_window.get(token, {}).get(layer)
        if not previous or not current:
            continue
        start = max(e['time_ns'] for e in previous)
        needed = min(e['time_ns'] for e in current)
        lead_ms = (needed - start) / 1e6
        read_ms = read['bytes'] / (6e9) * 1000
        eligible.append(lead_ms)
        covered.append(lead_ms >= read_ms)
    return {'batches_with_previous_layer': len(eligible), 'lead_ms_p50': percentile(eligible, .5),
            'lead_ms_p95': percentile(eligible, .95), 'lead_covers_6GBs_pct': 100 * sum(covered) / max(len(covered), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trace')
    ap.add_argument('--profile')
    ap.add_argument('--ram', type=int, default=151)
    ap.add_argument('--main-homes', type=int, default=3)
    ap.add_argument('--gpu-ranks', type=int, default=15)
    ap.add_argument('--replay', action='store_true')
    ap.add_argument('--predict', action='store_true')
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args()
    trace = read_trace(args.trace)
    report = {'summary': summary(trace), 'lead_time': lead_time(trace)}
    ws = windows(trace)
    if args.replay:
        report['replay'] = []
        for period in (64, 128, 256, 512, 1024):
            for policy in ('lru', 'window', 'window-cpu'):
                if policy == 'lru' and period != 64:
                    continue
                for margin in ((0, 1, 2) if policy == 'window' else (0,)):
                    report['replay'].append(replay(trace, args.ram, args.gpu_ranks, args.main_homes, args.profile,
                                                   policy, period, margin))
        for weight in (0.5, 2.0, 8.0):
            for tau in (16.0, 64.0, 256.0):
                report['replay'].append(replay(trace, args.ram, args.gpu_ranks, args.main_homes, args.profile,
                                               'blend-cpu', 256, 0, weight, tau))
    if args.predict and len(ws) >= 4:
        cut1, cut2 = len(ws) // 2, len(ws) * 3 // 4
        initial = None
        if args.profile:
            rank = read_profile(args.profile, trace['layers'], trace['experts'])
            initial = [set(rank[l][:args.gpu_ranks]) | set(rank[l][args.main_homes:args.main_homes + args.ram])
                       for l in range(trace['layers'])]
        freq, nxt, same = train_predictors(ws, cut1)
        report['predict_next_validation'] = predictor_metrics(ws, cut1, cut2, nxt, freq, 1.0, initial=initial)
        report['predict_next_test'] = predictor_metrics(ws, cut2, len(ws), nxt, freq, 1.0, initial=initial)
        report['predict_same_test'] = predictor_metrics(ws, cut2, len(ws), same, freq, 1.0, same=True, initial=initial)
        freq_file, next_file, same_file = train_predictors(ws, cut1, file_only=True)
        report['predict_next_file_test'] = predictor_metrics(ws, cut2, len(ws), next_file, freq_file, 1.0, initial=initial)
        report['predict_same_file_test'] = predictor_metrics(ws, cut2, len(ws), same_file, freq_file, 1.0, same=True,
                                                             initial=initial)
        freq_all, next_all, same_all = train_predictors(ws, len(ws))
        report['predict_next_all_fit'] = predictor_metrics(ws, cut2, len(ws), next_all, freq_all, 1.0, initial=initial)
    if args.json:
        print(json.dumps(report, indent=2))
        return
    s = report['summary']
    print(f"trace {s['trace_MiB']:.2f} MiB, windows {s['windows']}, lookups {s['lookups']}, "
          f"read {s['read_GiB']:.2f} GiB in {s['read_batches']} batches")
    print(f"read wait mean {s['wait_ms_mean']:.3f} ms, p50 {s['wait_ms_p50']:.3f}, p95 {s['wait_ms_p95']:.3f}; "
          f"reuse tokens p50 {s['reuse_tokens_p50']}, p95 {s['reuse_tokens_p95']}, p99 {s['reuse_tokens_p99']}")
    print('layer lookups unique vram% ram% file% reads')
    for x in s['layers']:
        print(f"{x['layer']:3d} {x['lookups']:7d} {x['unique']:5d} {x['vram_pct']:6.1f} {x['ram_pct']:6.1f} "
              f"{x['file_pct']:6.1f} {x['reads']:6d}")
    print('lead time:', report['lead_time'])
    for r in report.get('replay', []):
        print(f"replay {r['policy']:6s} period={r['period']:4d} margin={r['margin']} misses={r['misses']:5d}/"
              f"{r['lookups']} ({r['miss_pct']:.2f}%), read={r['read_GiB']:.2f} GiB")
    for name in ('predict_next_validation', 'predict_next_test', 'predict_same_test', 'predict_next_file_test',
                 'predict_same_file_test', 'predict_next_all_fit'):
        if name in report:
            print(name, json.dumps(report[name], sort_keys=True))


if __name__ == '__main__':
    main()
