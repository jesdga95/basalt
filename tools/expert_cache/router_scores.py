#!/usr/bin/env python3
"""Read bounded DeepSeek router traces and verify biased top-k selection, allowing only exact cutoff ties."""
import sys
sys.dont_write_bytecode = True
import argparse
import json
import struct
from pathlib import Path

import numpy as np

import trace_model

HEADER = struct.Struct('<8sIIiiiiQQ')
RECORD = struct.Struct('<QQqQiIII')


def selection_scores(logits, bias):
    raw = np.asarray(logits, dtype=np.float32)
    softplus = np.empty_like(raw)
    wide = raw > 20
    softplus[wide] = raw[wide]
    softplus[~wide] = np.log(1 + np.exp(raw[~wide]))
    return np.sqrt(softplus) + bias


def read_scores(path):
    with open(path, 'rb') as f:
        raw = f.read(HEADER.size)
        if len(raw) != HEADER.size:
            raise ValueError('short router trace header')
        magic, version, record_bytes, layers, experts, layer_lo, context_dimensions, max_records, header_bytes = HEADER.unpack(raw)
        if magic != b'BSROUT01' or version not in (1, 2) or header_bytes != HEADER.size or layer_lo < 0 or \
                context_dimensions < 0 or context_dimensions > 64 or (version == 1 and context_dimensions != 0) or \
                (version == 2 and context_dimensions == 0):
            raise ValueError('unsupported router trace')
        expected = RECORD.size + (experts * 2 + context_dimensions) * 4
        if record_bytes != expected or experts < 1 or layers < 1 or max_records < 1:
            raise ValueError('invalid router trace geometry')
        dtype_fields = [('sequence', '<u8'), ('position', '<i8'), ('window_ns', '<u8'), ('ready_ns', '<u8'),
                        ('layer', '<i4'), ('rows', '<u4'), ('flags', '<u4'), ('reserved', '<u4'),
                        ('logits', '<f4', (experts,)), ('bias', '<f4', (experts,))]
        if context_dimensions:
            dtype_fields.append(('context', '<f4', (context_dimensions,)))
        dtype = np.dtype(dtype_fields)
        if dtype.itemsize != record_bytes:
            raise ValueError('record layout mismatch')
        records = np.fromfile(f, dtype=dtype)
    if len(records) > max_records:
        raise ValueError('router trace exceeds its record cap')
    if len(records) and (np.any(np.diff(records['sequence']) != 1) or np.any(records['rows'] != 1) or
                         np.any(records['layer'] < layer_lo) or np.any(records['layer'] >= layers)):
        raise ValueError('noncontiguous or invalid router records')
    return {'layers': layers, 'experts': experts, 'layer_lo': layer_lo, 'max_records': max_records,
            'version': version, 'context_dimensions': context_dimensions,
            'record_bytes': record_bytes, 'bytes': header_bytes + len(records) * record_bytes, 'records': records}


def compare_tier(router, tier_path):
    ws = trace_model.windows(trace_model.read_trace(tier_path))
    groups = []
    for w in ws:
        for layer in sorted(w['layers']):
            ids = [e['expert'] for e in w['layers'][layer] if e['expert'] >= 0]
            if ids:
                groups.append((layer, ids))
    records = router['records']
    if len(groups) != len(records):
        return {'records': len(records), 'tier_groups': len(groups), 'count_mismatch': True}
    mismatches = overlaps = cutoff_ties = tie_equivalent = 0
    margins = []
    for (layer, ids), record in zip(groups, records):
        if layer != record['layer']:
            mismatches += 1
            continue
        scores = selection_scores(record['logits'], record['bias'])
        ranked = np.argsort(-scores, kind='stable')
        predicted = ranked[:len(ids)].tolist()
        actual = set(ids)
        overlaps += len(actual.intersection(predicted))
        cutoff = scores[ranked[len(ids) - 1]]
        tied_at_cutoff = len(ranked) > len(ids) and scores[ranked[len(ids)]] == cutoff
        cutoff_ties += int(tied_at_cutoff)
        if actual != set(predicted):
            equivalent = tied_at_cutoff and all(scores[e] >= cutoff for e in actual) and \
                         all(scores[e] <= cutoff for e in range(len(scores)) if e not in actual)
            if equivalent:
                tie_equivalent += 1
            else:
                mismatches += 1
        ordered = np.sort(scores)
        if len(ordered) > len(ids):
            margins.append(float(ordered[-len(ids)] - ordered[-len(ids) - 1]))
    lag = (records['ready_ns'] - records['window_ns']) / 1e6
    return {'records': len(records), 'tier_groups': len(groups), 'count_mismatch': False,
            'selection_mismatches': mismatches, 'cutoff_ties': cutoff_ties, 'tie_equivalent_selections': tie_equivalent,
            'parity_rule': 'exact IDs or a valid top-k set with bitwise-equal scores at the cutoff',
            'topk_overlap_pct': 100 * overlaps / max(sum(len(g[1]) for g in groups), 1),
            'selection_margin_median': float(np.median(margins)) if margins else 0,
            'window_to_ready_ms': {'mean': float(lag.mean()) if len(lag) else 0,
                                  'p50': float(np.percentile(lag, 50)) if len(lag) else 0,
                                  'p95': float(np.percentile(lag, 95)) if len(lag) else 0}}


def generated_rows(turns, positions, reset_before):
    resets = np.flatnonzero(reset_before).tolist() + [len(positions)]
    if len(resets) != len(turns) + 1:
        raise ValueError('turn/reset geometry mismatch')
    selected = []
    for index, turn in enumerate(turns):
        begin, end = resets[index:index + 2]
        prompt_tokens = turn['prompt_tokens']
        eligible = np.flatnonzero(positions[begin:end] >= prompt_tokens - 1)
        if not len(eligible):
            raise ValueError('no generated tokens after the prompt suffix')
        first = begin + int(eligible[0])
        if positions[first] != prompt_tokens - 1 or np.any(positions[first:end] < prompt_tokens - 1) or \
                np.any(np.diff(positions[first:end]) != 1) or end - first != turn['generated_tokens']:
            raise ValueError('generated-token positions do not align with the saved prompt/output')
        selected.extend(range(first, end))
    return np.asarray(selected, dtype=np.int64)


def dense_scores(record, sequence=None):
    import sequence_data
    if not record.get('router_valid'):
        raise ValueError('router capture has not passed tier-selection parity')
    if sequence is None:
        sequence = sequence_data.read_sequence(record['trace'])
    parsed = read_scores(record['router_trace'])
    layers, experts = parsed['layers'], parsed['experts']
    if layers != sequence['layers'] or experts != sequence['experts']:
        raise ValueError('router/tier geometry mismatch')
    source_rows = sequence.get('source_rows')
    if source_rows is not None:
        if len(parsed['records']) != sequence.get('source_token_count', len(source_rows)) * layers:
            raise ValueError('filtered router/tier token-count mismatch')
        records = parsed['records'].reshape(sequence.get('source_token_count', len(source_rows)), layers)[source_rows]
    else:
        if len(parsed['records']) != len(sequence['tokens']) * layers:
            raise ValueError('router/tier token-count mismatch')
        records = parsed['records'].reshape(len(sequence['tokens']), layers)
    if np.any(records['layer'] != np.arange(layers)[None, :]):
        raise ValueError('router layers are not in token order')
    position = records['position'][:, 0]
    if np.any(records['position'] != position[:, None]):
        raise ValueError('router layers disagree on the absolute position')
    if source_rows is None and record.get('turns'):
        selected = generated_rows(record['turns'], position, sequence['reset_before'])
        filtered = dict(sequence)
        for key, value in sequence.items():
            if isinstance(value, np.ndarray) and value.ndim and value.shape[0] == len(sequence['tokens']):
                filtered[key] = value[selected].copy()
        filtered['reset_before'] = sequence['reset_before'][selected].copy()
        begin = 0
        for turn in record['turns']:
            filtered['reset_before'][begin] = True
            begin += turn['generated_tokens']
        filtered['source_rows'] = selected
        filtered['source_token_count'] = len(sequence['tokens'])
        filtered['position'] = position[selected]
        sequence = filtered
        records = records[selected]
        position = position[selected]
    elif source_rows is None:
        sequence = dict(sequence, source_rows=np.arange(len(sequence['tokens']), dtype=np.int64),
                        source_token_count=len(sequence['tokens']), position=position.copy())
    for t in range(1, len(sequence['tokens'])):
        if not sequence['reset_before'][t] and position[t] != position[t - 1] + 1:
            raise ValueError(f'router positions do not match contiguous decode at token {t}: {position[t - 1]} -> {position[t]}')
    scores = selection_scores(records['logits'], records['bias'])
    return sequence, scores, records['logits'].copy(), records['bias'].copy()


def dense_context(record):
    sequence, _, raw, bias = dense_scores(record)
    parsed = read_scores(record['router_trace'])
    dimensions = parsed['context_dimensions']
    if not dimensions:
        raise ValueError('router trace has no input projection')
    context = parsed['records']['context'].reshape(sequence['source_token_count'], parsed['layers'], dimensions)[sequence['source_rows']].copy()
    return sequence, raw, bias, context


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('trace')
    ap.add_argument('--tier', help='matching expert-tier trace for selection parity')
    ap.add_argument('--json-out')
    args = ap.parse_args()
    router = read_scores(args.trace)
    report = {'trace': args.trace, 'records': len(router['records']), 'layers': router['layers'],
              'version': router['version'], 'context_dimensions': router['context_dimensions'],
              'experts': router['experts'], 'bytes': router['bytes'], 'max_records': router['max_records'],
              'capped': len(router['records']) == router['max_records']}
    if args.tier:
        report['parity'] = compare_tier(router, args.tier)
    text = json.dumps(report, indent=2)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text + '\n')
    if args.tier and (report['parity'].get('count_mismatch') or report['parity'].get('selection_mismatches')):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
