#!/usr/bin/env python3
import numpy as np

import trace_model as analysis


def simulate(trace, window, period=256, margin=0.0, segmented=True, capacity=129, main_homes=6, gpu_ranks=15,
             profile=None):
    if profile is None:
        raise ValueError('an expert profile is required')
    rank = analysis.read_profile(profile, trace['layers'], trace['experts'])
    ws = analysis.windows(trace)
    ram = []
    region = []
    stamps = []
    heat = []
    for layer in range(trace['layers']):
        initial = rank[layer][main_homes:main_homes + capacity]
        ram.append(set(initial))
        reg = np.zeros(trace['experts'], dtype=np.int8)
        reg[initial] = 3 if segmented else 2
        reg[initial[-window:]] = 1
        region.append(reg)
        st = {e: 0 for e in initial}
        for r in range(main_homes, gpu_ranks):
            if rank[layer][r] in ram[layer]:
                st[rank[layer][r]] = r - main_homes + 1
        stamps.append(st)
        heat.append(np.zeros(trace['experts'], dtype=float))
    misses = 0
    lookups = 0
    tick = max(0, gpu_ranks - main_homes)
    last_period = 0
    per_layer = [0] * trace['layers']
    for w in ws:
        current_period = w['token'] // period
        if current_period != last_period:
            for layer in range(trace['layers']):
                heat[layer] *= .5
            last_period = current_period
        for layer in sorted(w['layers']):
            events = [e for e in w['layers'][layer] if 0 <= e['expert'] < trace['experts']]
            busy = {e['expert'] for e in events}
            seen = set()
            for event in events:
                e = event['expert']
                tick += 1
                if e in seen:
                    continue
                seen.add(e)
                if e in ram[layer]:
                    stamps[layer][e] = tick
                if e in rank[layer][:gpu_ranks]:
                    continue
                lookups += 1
                heat[layer][e] += 1
                if e in ram[layer]:
                    if segmented and region[layer][e] == 2:
                        region[layer][e] = 3
                        protected = np.flatnonzero(region[layer] == 3)
                        if len(protected) > (capacity - window) * .8:
                            oldest = min(protected, key=lambda x: (stamps[layer][x], x))
                            region[layer][oldest] = 2
                    continue
                misses += 1
                per_layer[layer] += 1
                win = np.flatnonzero(region[layer] == 1)
                if len(win) < window:
                    ram[layer].add(e)
                    region[layer][e] = 1
                    stamps[layer][e] = tick
                    continue
                candidate = min(win, key=lambda x: (stamps[layer][x], x))
                main = [x for x in np.flatnonzero(region[layer] >= 2) if x not in busy]
                if not main:
                    ram[layer].remove(candidate)
                    region[layer][candidate] = 0
                    ram[layer].add(e)
                    region[layer][e] = 1
                    stamps[layer][e] = tick
                    continue
                probationary = [x for x in main if region[layer][x] == 2]
                choices = probationary or main
                victim = min(choices, key=lambda x: (stamps[layer][x], x))
                promote = heat[layer][candidate] + margin > heat[layer][victim]
                ram[layer].remove(candidate)
                region[layer][candidate] = 0
                if promote:
                    ram[layer].remove(victim)
                    region[layer][victim] = 0
                    ram[layer].add(candidate)
                    region[layer][candidate] = 2
                    stamps[layer][candidate] = tick
                ram[layer].add(e)
                region[layer][e] = 1
                stamps[layer][e] = tick
    return {'policy': 'wtinylfu' if segmented else 'frequency-2q', 'window': window, 'period': period, 'margin': margin,
            'lookups': lookups, 'misses': misses, 'read_GiB': misses * trace['sizes'][0] / 2**30,
            'miss_pct': 100 * misses / max(lookups, 1), 'per_layer': per_layer}
