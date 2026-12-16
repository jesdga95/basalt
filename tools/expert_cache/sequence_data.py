#!/usr/bin/env python3
"""Convert bounded expert-tier traces into dense, model-independent routing sequences."""
import sys
sys.dont_write_bytecode = True
import argparse
import json
from pathlib import Path

import numpy as np

import trace_model

EVENT_DTYPE = np.dtype([
    ('sequence', '<u8'), ('token', '<u8'), ('time_ns', '<u8'), ('kind', '<u4'),
    ('layer', '<i4'), ('expert', '<i4'), ('victim', '<i4'), ('before', '<u4'),
    ('after', '<u4'), ('flags', '<u4'), ('count', '<u4'), ('bytes', '<u8'), ('wait_ns', '<u8'),
])
assert EVENT_DTYPE.itemsize == trace_model.EVENT.size


def read_events(path):
    with open(path, 'rb') as f:
        raw = f.read(trace_model.HEADER.size)
        if len(raw) != trace_model.HEADER.size:
            raise ValueError(f'{path}: short trace header')
        magic, version, event_bytes, layers, experts, layer_lo, _, header_bytes = trace_model.HEADER.unpack(raw)
        if magic != b'BSTIER01' or version != 1 or event_bytes != trace_model.EVENT.size:
            raise ValueError(f'{path}: unsupported trace')
        if header_bytes != trace_model.HEADER.size + layers * 8:
            raise ValueError(f'{path}: bad header size')
        sizes = np.fromfile(f, dtype='<u8', count=layers)
        events = np.fromfile(f, dtype=EVENT_DTYPE)
    if len(sizes) != layers:
        raise ValueError(f'{path}: short layer-size array')
    return {'path': str(path), 'layers': layers, 'experts': experts, 'layer_lo': layer_lo,
            'sizes': sizes, 'events': events}


def read_sequence(path):
    trace = read_events(path)
    events = trace['events']
    lookup = events[events['kind'] == 2]
    begins = events[(events['kind'] == 1) & (events['count'] == 1)]
    if not len(lookup) or not len(begins):
        raise ValueError(f'{path}: no complete decode lookups')
    tokens = begins['token']
    reset_before = np.zeros(len(tokens), dtype=bool)
    for event in events[events['kind'] == 6]:
        at = int(np.searchsorted(tokens, event['token'], side='right'))
        if at < len(tokens):
            reset_before[at] = True
    if len(np.unique(tokens)) != len(tokens):
        raise ValueError(f'{path}: repeated token windows require splitting at request resets first')
    token_map = {int(token): i for i, token in enumerate(tokens)}
    lookup = lookup[np.isin(lookup['token'], tokens)]
    if not len(lookup):
        raise ValueError(f'{path}: no lookups in scalar decode windows')
    if any(int(token) not in token_map for token in lookup['token']):
        raise ValueError(f'{path}: lookup outside a sampled decode window')
    layers, width = trace['layers'], int(lookup['count'].max())
    shape = (len(tokens), layers, width)
    experts = np.full(shape, -1, dtype=np.int32)
    before = np.full(shape, 255, dtype=np.uint8)
    after = np.full(shape, 255, dtype=np.uint8)
    victim = np.full(shape, -1, dtype=np.int32)
    flags = np.zeros(shape, dtype=np.uint8)
    lookup_ns = np.zeros((len(tokens), layers), dtype=np.uint64)
    keys = lookup['token'].astype(np.int64) * layers + lookup['layer']
    changes = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    group = np.cumsum(np.r_[True, keys[1:] != keys[:-1]]) - 1
    counts = np.diff(np.r_[changes, len(lookup)])
    if len(np.unique(keys)) != len(changes) or np.any(counts != lookup['count'][changes]):
        raise ValueError(f'{path}: noncontiguous or inconsistent layer lookup groups')
    slots = np.arange(len(lookup)) - np.repeat(changes, counts)
    ti = np.asarray([token_map[int(t)] for t in lookup['token']], dtype=np.int64)
    li = lookup['layer'].astype(np.int64)
    expert_sizes = np.repeat(trace['sizes'][:, None], trace['experts'], axis=1).astype(np.uint64)
    valid_experts = lookup['expert'] >= 0
    expert_sizes[li[valid_experts], lookup['expert'][valid_experts]] = lookup['bytes'][valid_experts]
    if np.any((li < 0) | (li >= layers)) or np.any(slots >= width):
        raise ValueError(f'{path}: invalid lookup geometry')
    experts[ti, li, slots] = lookup['expert']
    before[ti, li, slots] = lookup['before']
    after[ti, li, slots] = lookup['after']
    victim[ti, li, slots] = lookup['victim']
    flags[ti, li, slots] = lookup['flags']
    np.maximum.at(lookup_ns, (ti, li), lookup['time_ns'])
    read_start_ns = np.zeros((len(tokens), layers), dtype=np.uint64)
    read_done_ns = np.zeros_like(read_start_ns)
    read_wait_ns = np.zeros_like(read_start_ns)
    read_bytes = np.zeros_like(read_start_ns)
    read_count = np.zeros((len(tokens), layers), dtype=np.uint16)
    for kind, destination in ((3, read_start_ns), (4, read_done_ns)):
        rows = events[events['kind'] == kind]
        for e in rows:
            token, layer = int(e['token']), int(e['layer'])
            if token in token_map and 0 <= layer < layers:
                destination[token_map[token], layer] = e['time_ns']
    rows = events[events['kind'] == 4]
    for e in rows:
        token, layer = int(e['token']), int(e['layer'])
        if token in token_map and 0 <= layer < layers:
            at = (token_map[token], layer)
            read_wait_ns[at] = e['wait_ns']
            read_bytes[at] = e['bytes']
            read_count[at] = e['count']
    return {'trace': str(path), 'layers': layers, 'experts': trace['experts'], 'layer_lo': trace['layer_lo'],
            'sizes': trace['sizes'], 'expert_sizes': expert_sizes, 'tokens': tokens.astype(np.uint64),
            'reset_before': reset_before, 'expert_ids': experts,
            'before': before, 'after': after, 'victim': victim, 'flags': flags, 'lookup_ns': lookup_ns,
            'read_start_ns': read_start_ns, 'read_done_ns': read_done_ns, 'read_wait_ns': read_wait_ns,
            'read_bytes': read_bytes, 'read_count': read_count}


def next_use_distances(expert_ids, n_experts):
    """Distance to each expert's next use, excluding the current token; a large sentinel means no later use."""
    tokens, layers, _ = expert_ids.shape
    never = np.iinfo(np.int32).max // 2
    next_at = np.full((layers, n_experts), never, dtype=np.int32)
    distance = np.full((tokens, layers, n_experts), never, dtype=np.int32)
    for t in range(tokens - 1, -1, -1):
        distance[t] = next_at - t
        ids = expert_ids[t]
        for layer in range(layers):
            valid = ids[layer][ids[layer] >= 0]
            next_at[layer, valid] = t
    return distance


def active_vram_count(sequence, configured):
    if 'before' in sequence:
        return configured if np.any(sequence['before'] == 0) else 0
    return configured if any(e['kind'] == 2 and e['before'] == 0 for e in sequence['events']) else 0


def active_vram_tokens(sequence, configured):
    return np.any(sequence['before'] == 0, axis=(1, 2)).astype(np.int32) * configured


def hardware_summary(sequence):
    started = (sequence['read_start_ns'] > 0) & (sequence['read_done_ns'] > 0)
    latency = (sequence['read_done_ns'][started] - sequence['read_start_ns'][started]) / 1e6
    lead = []
    covered = []
    for t in range(len(sequence['tokens'])):
        for layer in range(1, sequence['layers']):
            if not started[t, layer] or not sequence['lookup_ns'][t, layer - 1]:
                continue
            value = (int(sequence['read_start_ns'][t, layer]) - int(sequence['lookup_ns'][t, layer - 1])) / 1e6
            lead.append(value)
            read_ms = (int(sequence['read_done_ns'][t, layer]) - int(sequence['read_start_ns'][t, layer])) / 1e6
            covered.append(value >= read_ms)
    def stats(values):
        values = np.asarray(values, dtype=np.float64)
        if not len(values):
            return {'n': 0}
        return {'n': len(values), 'mean': float(values.mean()),
                **{f'p{p}': float(np.percentile(values, p)) for p in (50, 90, 95, 99)}}
    return {'read_batch_ms': stats(latency), 'previous_layer_lead_ms': stats(lead),
            'covered_by_one_layer_pct': 100 * float(np.mean(covered)) if covered else 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('trace')
    ap.add_argument('--out', help='optional uncompressed NumPy sequence archive')
    args = ap.parse_args()
    sequence = read_sequence(args.trace)
    if args.out:
        np.savez(args.out, **{k: v for k, v in sequence.items() if isinstance(v, np.ndarray)})
    print(json.dumps({'trace': args.trace, 'tokens': len(sequence['tokens']), 'layers': sequence['layers'],
                      'routed_per_layer': sequence['expert_ids'].shape[2], 'experts': sequence['experts'],
                      'lookup_records': int(np.count_nonzero(sequence['expert_ids'] >= 0)),
                      'hardware': hardware_summary(sequence)}, indent=2))


if __name__ == '__main__':
    main()
