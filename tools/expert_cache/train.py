#!/usr/bin/env python3
import sys
sys.dont_write_bytecode = True
import argparse
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trace_model as tier
import policy_model as policy
import sequence_data

PROFILE = None
BASE = ['log_age', 'never_used', 'log_previous_gap', 'log_heat32', 'log_heat256', 'log_count', 'profile_rank',
        'log_token', 'current_jaccard', 'current_size', 'shared_vram_ram', 'home_file', 'home_ram', 'home_vram', 'home_peer']


def feature_names(layers):
    return BASE + [f'layer_{i}' for i in range(layers)] + ['bias']


def profile_for(record):
    path = record.get('profile') or PROFILE
    if not path:
        raise ValueError('give --profile or record a profile for every task')
    return path


class History:
    def __init__(self, rank, main_homes=6, gpu_ranks=15):
        self.layers = len(rank)
        self.experts = len(rank[0])
        self.last = np.full((self.layers, self.experts), -1, dtype=np.int64)
        self.gap = np.zeros_like(self.last)
        self.heat32 = np.zeros((self.layers, self.experts), dtype=np.float32)
        self.heat256 = np.zeros_like(self.heat32)
        self.count = np.zeros_like(self.last)
        self.previous = [set() for _ in rank]
        self.token = 0
        self.profile_rank = np.empty((self.layers, self.experts), dtype=np.float32)
        self.shared = np.zeros((self.layers, self.experts), dtype=np.float32)
        for layer in range(self.layers):
            for r, e in enumerate(rank[layer]):
                self.profile_rank[layer, e] = r / max(self.experts - 1, 1)
            self.shared[layer, rank[layer][main_homes:gpu_ranks]] = 1

    def advance(self, token):
        for period, heat in ((32, self.heat32), (256, self.heat256)):
            if self.token // period != token // period:
                heat *= .5
        self.token = token

    def context(self, layer, current):
        union = self.previous[layer] | current
        return len(self.previous[layer] & current) / max(len(union), 1)

    def features(self, layer, ids, current, home=2):
        ids = np.asarray(ids, dtype=int)
        n = len(ids)
        x = np.zeros((n, 15 + self.layers + 1), dtype=np.float32)
        if n == 0:
            return x
        last = self.last[layer, ids]
        age = np.where(last < 0, 1000, self.token - last)
        x[:, 0] = np.log1p(age)
        x[:, 1] = last < 0
        x[:, 2] = np.log1p(self.gap[layer, ids])
        x[:, 3] = np.log1p(self.heat32[layer, ids])
        x[:, 4] = np.log1p(self.heat256[layer, ids])
        x[:, 5] = np.log1p(self.count[layer, ids])
        x[:, 6] = self.profile_rank[layer, ids]
        x[:, 7] = np.log1p(self.token)
        x[:, 8] = self.context(layer, current)
        x[:, 9] = len(current) / 6
        x[:, 10] = self.shared[layer, ids]
        homes = np.broadcast_to(np.asarray(home, dtype=int), (n,))
        x[:, 11] = homes == 3
        x[:, 12] = homes == 2
        x[:, 13] = homes == 0
        x[:, 14] = homes == 1
        x[:, 15 + layer] = 1
        x[:, -1] = 1
        return x

    def note(self, layer, e):
        last = self.last[layer, e]
        if last >= 0:
            self.gap[layer, e] = self.token - last
        self.last[layer, e] = self.token
        self.heat32[layer, e] += 1
        self.heat256[layer, e] += 1
        self.count[layer, e] += 1

    def finish_layer(self, layer, current):
        self.previous[layer] = set(current)


def task_slug(task):
    return task.get('slug') or task.get('id')


def task_record(manifest, slug):
    return next(t for t in manifest['tasks'] if task_slug(t) == slug and t['status'] == 'ok')


def dataset(manifest, slugs, horizon, resident_stride=16):
    xs, ys = [], []
    for slug in slugs:
        record = task_record(manifest, slug)
        trace = tier.read_trace(record['trace'])
        rank = tier.read_profile(profile_for(record), trace['layers'], trace['experts'])
        ws = tier.windows(trace)
        main = record['measurement']['homes']['main']
        positions = [[[] for _ in range(trace['experts'])] for _ in range(trace['layers'])]
        for w in ws:
            for layer, events in w['layers'].items():
                for e in events:
                    if e['expert'] >= 0:
                        positions[layer][e['expert']].append(w['token'])
        positions = [[np.asarray(at, dtype=np.int64) for at in layer] for layer in positions]

        def near(layer, expert, token):
            at = positions[layer][expert]
            i = np.searchsorted(at, token + 1)
            return i < len(at) and at[i] - token <= horizon

        history = History(rank, main)
        ram = [set(rank[l][main:main + 129]) for l in range(trace['layers'])]
        for w in ws:
            history.advance(w['token'])
            for layer in sorted(w['layers']):
                events = [e for e in w['layers'][layer] if e['expert'] >= 0]
                current = {e['expert'] for e in events}
                for e in events:
                    xs.append(history.features(layer, [e['expert']], current, e['before'])[0])
                    ys.append(near(layer, e['expert'], w['token']))
                    history.note(layer, e['expert'])
                if resident_stride > 0:
                    for expert in sorted(ram[layer] - current):
                        if (w['token'] + expert) % resident_stride == 0:
                            xs.append(history.features(layer, [expert], current, home=2)[0])
                            ys.append(near(layer, expert, w['token']))
                for e in events:
                    if e['victim'] >= 0:
                        ram[layer].discard(e['victim'])
                    if e['before'] == 3 and e['after'] == 2:
                        ram[layer].add(e['expert'])
                history.finish_layer(layer, current)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


class Logistic:
    def __init__(self, mean, std, weight, bias):
        self.mean = mean
        self.std = std
        self.weight = weight
        self.bias = bias

    def predict(self, x):
        z = (x[..., :-1] - self.mean[:-1]) / self.std[:-1] @ self.weight + self.bias
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def metrics(y, p):
    eps = 1e-7
    loss = -float(np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))
    brier = float(np.mean((p - y) ** 2))
    order = np.argsort(p)
    sorted_p = p[order]
    sorted_y = y[order]
    ranks = np.empty(len(y), dtype=float)
    at = 0
    while at < len(y):
        end = at + 1
        while end < len(y) and sorted_p[end] == sorted_p[at]:
            end += 1
        ranks[order[at:end]] = (at + end + 1) / 2
        at = end
    pos = int(y.sum())
    neg = len(y) - pos
    auc = (float(ranks[y == 1].sum()) - pos * (pos + 1) / 2) / max(pos * neg, 1)
    threshold = np.quantile(p, .9)
    chosen = p >= threshold
    precision = float(y[chosen].mean()) if chosen.any() else 0
    return {'logloss': loss, 'brier': brier, 'auc': auc, 'positive_pct': 100 * float(y.mean()),
            'top_decile_precision_pct': 100 * precision, 'top_decile_recall_pct': 100 * float(y[chosen].sum() / max(y.sum(), 1))}


def fit(x, y, xv, yv, epochs=10, seed=0):
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    mean[-1] = 0
    std[-1] = 1
    std = np.where(std < 1e-6, 1, std)
    x = (x[:, :-1] - mean[:-1]) / std[:-1]
    xv = (xv[:, :-1] - mean[:-1]) / std[:-1]
    nfeat = x.shape[1]
    w = np.zeros(nfeat, dtype=np.float64)
    b = 0.0
    mw = np.zeros_like(w)
    vw = np.zeros_like(w)
    mb = vb = 0.0
    rng = np.random.default_rng(seed)
    step = 0
    best = None
    best_loss = float('inf')
    history = []
    for epoch in range(epochs):
        for start in range(0, len(y), 8192):
            idx = rng.permutation(len(y))[:min(8192, len(y))]
            xb, yb = x[idx], y[idx]
            z = xb @ w + b
            p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
            dz = (p - yb) / len(yb)
            gw = xb.T @ dz + 1e-5 * w
            gb = float(dz.sum())
            step += 1
            mw = .9 * mw + .1 * gw
            vw = .999 * vw + .001 * gw * gw
            mb = .9 * mb + .1 * gb
            vb = .999 * vb + .001 * gb * gb
            rate = .02 * np.sqrt(1 - .999 ** step) / (1 - .9 ** step)
            w -= rate * mw / (np.sqrt(vw) + 1e-8)
            b -= rate * mb / (np.sqrt(vb) + 1e-8)
        vm = metrics(yv, 1 / (1 + np.exp(-np.clip(xv @ w + b, -30, 30))))
        history.append({'epoch': epoch + 1, 'validation': vm})
        if vm['logloss'] < best_loss:
            best_loss = vm['logloss']
            best = Logistic(mean.copy(), std.copy(), w.copy(), float(b))
    return best, history


def replay(record, model=None, admit=False):
    trace = tier.read_trace(record['trace'])
    rank = tier.read_profile(profile_for(record), trace['layers'], trace['experts'])
    main = record['measurement']['homes']['main']
    capacity = record['measurement']['homes']['ram']
    active = sequence_data.active_vram_count(trace, record['measurement'].get('vram_per_layer') or 15)
    history = History(rank, main, active)
    ram = [set(rank[l][main:main + capacity]) for l in range(trace['layers'])]
    gpu = [set(rank[l][:active]) for l in range(trace['layers'])]
    stamps = []
    for layer in range(trace['layers']):
        st = {e: 0 for e in ram[layer]}
        for r in range(main, active):
            if rank[layer][r] in ram[layer]:
                st[rank[layer][r]] = r - main + 1
        stamps.append(st)
    tick = active - main
    misses = 0
    lookups = 0
    for w in tier.windows(trace):
        history.advance(w['token'])
        for layer in sorted(w['layers']):
            events = [e for e in w['layers'][layer] if 0 <= e['expert'] < trace['experts']]
            current = {e['expert'] for e in events}
            busy = set(current)
            for event in events:
                e = event['expert']
                tick += 1
                if e in ram[layer]:
                    stamps[layer][e] = tick
                if e not in gpu[layer]:
                    lookups += 1
                    if e not in ram[layer]:
                        misses += 1
                        eligible = [v for v in ram[layer] if v not in busy]
                        if eligible:
                            if model is None:
                                victim = min(eligible, key=lambda v: (stamps[layer][v], v))
                            else:
                                features = history.features(layer, eligible, current, home=2)
                                score = model.predict(features)
                                best_index = int(np.argmin(score))
                                victim = eligible[best_index]
                                incoming_score = model.predict(history.features(layer, [e], current, home=3))[0] if admit else 1.0
                                if incoming_score >= score[best_index]:
                                    ram[layer].remove(victim)
                                    ram[layer].add(e)
                                    stamps[layer][e] = tick
                            if model is None:
                                ram[layer].remove(victim)
                                ram[layer].add(e)
                                stamps[layer][e] = tick
                history.note(layer, e)
            history.finish_layer(layer, current)
    return {'lookups': lookups, 'misses': misses, 'read_GiB': misses * trace['sizes'][0] / 2**30}


def oracle(record):
    trace = tier.read_trace(record['trace'])
    rank = tier.read_profile(profile_for(record), trace['layers'], trace['experts'])
    main = record['measurement']['homes']['main']
    capacity = record['measurement']['homes']['ram']
    active = sequence_data.active_vram_count(trace, record['measurement'].get('vram_per_layer') or 15)
    misses = 0
    lookups = 0
    for layer in range(trace['layers']):
        gpu = set(rank[layer][:active])
        ram = set(rank[layer][main:main + capacity])
        records = []
        for w in tier.windows(trace):
            events = [e for e in w['layers'].get(layer, []) if 0 <= e['expert'] < trace['experts']]
            busy = {e['expert'] for e in events}
            ids = []
            for e in events:
                if e['expert'] not in gpu and e['expert'] not in ids:
                    ids.append(e['expert'])
            if ids:
                records.append((busy, ids))
        flat = [(busy, e) for busy, ids in records for e in ids]
        positions = {}
        for i, (_, e) in enumerate(flat):
            positions.setdefault(e, []).append(i)
        cursor = {e: 0 for e in positions}
        for i, (busy, e) in enumerate(flat):
            if e not in ram:
                misses += 1
                eligible = [v for v in ram if v not in busy]
                if eligible:
                    def next_use(v):
                        c = cursor.get(v, 0)
                        at = positions.get(v, [])
                        return at[c] if c < len(at) else float('inf')
                    victim = max(eligible, key=lambda v: (next_use(v), v))
                    ram.remove(victim)
                    ram.add(e)
            cursor[e] += 1
        lookups += len(flat)
    return {'lookups': lookups, 'misses': misses, 'read_GiB': misses * trace['sizes'][0] / 2**30}


def controls(record):
    trace = tier.read_trace(record['trace'])
    main = record['measurement']['homes']['main']
    return {
        'window': tier.replay(trace, 129, 15, main, profile_for(record), 'window-cpu', 256),
        'probationary_w1': policy.simulate(trace, 1, 32, 1.0, False, main_homes=main, profile=profile_for(record)),
        'probationary_w16': policy.simulate(trace, 16, 32, 1.0, False, main_homes=main, profile=profile_for(record)),
        'belady': oracle(record),
    }


def total_rows(rows):
    out = {'lru': sum(x['lru']['misses'] for x in rows), 'learned': sum(x['learned']['misses'] for x in rows),
           'learned_eviction': sum(x['learned_eviction']['misses'] for x in rows)}
    for name in ('window', 'probationary_w1', 'probationary_w16', 'belady'):
        out[name] = sum(x[name]['misses'] for x in rows)
    return out


def export_model_json(model, horizon, layers, experts, names, path):
    document = {'format': 1, 'horizon': horizon, 'layers': layers, 'experts': experts, 'features': names,
                'mean': model.mean.tolist(), 'std': model.std.tolist(), 'weight': model.weight.tolist(), 'bias': model.bias}
    if len(model.weight) != 15 + layers or len(model.mean) != len(model.weight) + 1 or len(model.std) != len(model.mean):
        raise ValueError('model geometry does not match its feature arrays')
    if not np.isfinite(model.weight).all() or not np.isfinite(model.mean).all() or not np.isfinite(model.std).all() or not (model.std > 0).all():
        raise ValueError('model contains non-finite weights or invalid standard deviations')
    Path(path).write_text(json.dumps(document, separators=(',', ':')) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--corpus', required=True, help='directory containing manifest.json and the task traces')
    ap.add_argument('--profile', required=True, help='expert profile used by the captured model')
    ap.add_argument('--horizons', default='16,32,64')
    ap.add_argument('--resident-stride', type=int, default=16)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    global PROFILE
    PROFILE = args.profile
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    corpus = Path(args.corpus)
    manifest = json.loads((corpus / 'manifest.json').read_text())
    splits = {name: [task_slug(t) for t in manifest['tasks'] if t['status'] == 'ok' and t['split'] == name]
              for name in ('train', 'validation', 'test')}
    if not all(splits.values()):
        raise SystemExit('need complete train/validation/test tasks')
    first_trace = tier.read_trace(task_record(manifest, splits['train'][0])['trace'])
    names = feature_names(first_trace['layers'])
    report = {'scope': 'Pilot only; whole-task splits, not a universal model', 'splits': splits, 'feature_names': names,
              'profile': PROFILE, 'resident_stride': args.resident_stride, 'models': []}
    for horizon in [int(x) for x in args.horizons.split(',')]:
        print('horizon', horizon, flush=True)
        x, y = dataset(manifest, splits['train'], horizon, args.resident_stride)
        xv, yv = dataset(manifest, splits['validation'], horizon, args.resident_stride)
        model, history = fit(x, y, xv, yv, args.epochs)
        val_predictions = model.predict(xv)
        entry = {'horizon': horizon, 'train_examples': len(y), 'validation_examples': len(yv), 'fit_history': history,
                 'validation_metrics': metrics(yv, val_predictions), 'validation_replay': []}
        for slug in splits['validation']:
            record = task_record(manifest, slug)
            lru = replay(record)
            learned_eviction = replay(record, model)
            learned = replay(record, model, admit=True)
            entry['validation_replay'].append({'slug': slug, 'lru': lru, 'learned': learned,
                                               'learned_eviction': learned_eviction, **controls(record),
                                               'read_reduction_pct': 100 * (1 - learned['misses'] / lru['misses'])})
        entry['validation_total'] = total_rows(entry['validation_replay'])
        report['models'].append(entry)
        np.savez(out / f'model-h{horizon}.npz', mean=model.mean, std=model.std, weight=model.weight, bias=model.bias,
                 horizon=horizon, feature_names=np.asarray(names))
        export_model_json(model, horizon, first_trace['layers'], first_trace['experts'], names, out / f'model-h{horizon}.json')
        (out / 'training-report.json').write_text(json.dumps(report, indent=2) + '\n')
        print('validation', entry['validation_total'], entry['validation_metrics'], flush=True)
    best = min(report['models'], key=lambda m: m['validation_total']['learned'])
    horizon = best['horizon']
    model_data = np.load(out / f'model-h{horizon}.npz')
    model = Logistic(model_data['mean'], model_data['std'], model_data['weight'], float(model_data['bias']))
    test = []
    for slug in splits['test']:
        record = task_record(manifest, slug)
        lru = replay(record)
        learned_eviction = replay(record, model)
        learned = replay(record, model, admit=True)
        test.append({'slug': slug, 'lru': lru, 'learned': learned, 'learned_eviction': learned_eviction, **controls(record),
                     'read_reduction_pct': 100 * (1 - learned['misses'] / lru['misses'])})
        print('test', test[-1], flush=True)
    report['selected_horizon'] = horizon
    report['test_replay'] = test
    report['test_total'] = total_rows(test)
    report['test_read_reduction_pct'] = 100 * (1 - report['test_total']['learned'] / report['test_total']['lru'])
    (out / 'training-report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('selected horizon', horizon, 'test', report['test_total'], 'reduction', report['test_read_reduction_pct'], flush=True)


if __name__ == '__main__':
    main()
