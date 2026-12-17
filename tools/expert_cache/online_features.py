#!/usr/bin/env python3
"""Causal 128-feature observations and delayed multi-horizon labels for local online learners."""
import sys
sys.dont_write_bytecode = True
import heapq

import numpy as np

import context_features
import sequence_data
import trace_model

HORIZONS = (1, 4, 16, 64)
LONG_HORIZONS = HORIZONS + (128, 256)
PENDING_LABEL_CAP = 524288
RESIDUAL_SAMPLE_CAP = 131072
BASE_FEATURES = 56
FEATURES = 128


class FeatureView:
    def __init__(self, record, tokenizer, horizons=HORIZONS):
        self.horizons = tuple(horizons)
        if len(self.horizons) < 4 or self.horizons[:4] != HORIZONS or \
                any(b <= a for a, b in zip(self.horizons, self.horizons[1:])):
            raise ValueError('online horizons must extend 1, 4, 16, 64 in increasing order')
        self.record = record
        sequence, _, _, projection, prompt, metadata = context_features.causal_context(record, tokenizer)
        self.sequence = sequence
        self.projection = projection.astype(np.float32)
        self.prompt = prompt.astype(np.float32)
        self.metadata = metadata
        self.tokens, self.layers, self.experts = len(sequence['tokens']), sequence['layers'], sequence['experts']
        self.ids = sequence['expert_ids']
        self.before = sequence['before']
        self.after = sequence['after']
        self.victim = sequence['victim']
        self.distances = sequence_data.next_use_distances(self.ids, self.experts)
        self.rank = trace_model.read_profile(record['profile'], self.layers, self.experts)
        self.main = record['measurement']['homes']['main']
        configured = record['measurement'].get('vram_per_layer')
        self.vram = 15 if configured is None else int(configured)
        self.capacity = record['measurement']['homes']['ram']
        self.profile_rank = np.empty((self.layers, self.experts), dtype=np.float32)
        self.shared = np.zeros_like(self.profile_rank)
        for layer, row in enumerate(self.rank):
            for rank, expert in enumerate(row):
                self.profile_rank[layer, expert] = rank / max(self.experts - 1, 1)
            self.shared[layer, row[self.main:self.vram]] = 1
        shape = (self.tokens, self.layers, self.experts)
        self.age = np.zeros(shape, dtype=np.float32)
        self.gap = np.zeros(shape, dtype=np.float32)
        self.heat32 = np.zeros(shape, dtype=np.float32)
        self.heat256 = np.zeros(shape, dtype=np.float32)
        self.count = np.zeros(shape, dtype=np.float32)
        self.jaccard = np.zeros((self.tokens, self.layers), dtype=np.float32)
        self.current_size = np.zeros((self.tokens, self.layers), dtype=np.float32)
        self.request_end = np.empty(self.tokens, dtype=np.int64)
        self._history()

    def _history(self):
        last = np.full((self.layers, self.experts), -1, dtype=np.int64)
        gap = np.zeros_like(last)
        count = np.zeros_like(last)
        heat32 = np.zeros((self.layers, self.experts), dtype=np.float32)
        heat256 = np.zeros_like(heat32)
        previous = [set() for _ in range(self.layers)]
        end = self.tokens
        for t in range(self.tokens - 1, -1, -1):
            self.request_end[t] = end
            if self.sequence['reset_before'][t]:
                end = t
        for t in range(self.tokens):
            if self.sequence['reset_before'][t]:
                last.fill(-1)
                gap.fill(0)
                count.fill(0)
                heat32.fill(0)
                heat256.fill(0)
                previous = [set() for _ in range(self.layers)]
            if t // 32 != (t - 1) // 32:
                heat32 *= .5
            if t // 256 != (t - 1) // 256:
                heat256 *= .5
            for layer in range(self.layers):
                selected = self.ids[t, layer]
                valid = selected[selected >= 0]
                current = set(map(int, valid))
                union = previous[layer] | current
                self.jaccard[t, layer] = len(previous[layer] & current) / max(len(union), 1)
                self.current_size[t, layer] = len(current)
                self.age[t, layer] = np.where(last[layer] < 0, 1000, t - last[layer])
                self.gap[t, layer] = gap[layer]
                self.count[t, layer] = count[layer]
                self.heat32[t, layer] = heat32[layer]
                self.heat256[t, layer] = heat256[layer]
                if len(valid):
                    old = last[layer, valid]
                    gap[layer, valid] = np.where(old >= 0, t - old, gap[layer, valid])
                    last[layer, valid] = t
                    count[layer, valid] += 1
                    heat32[layer, valid] += 1
                    heat256[layer, valid] += 1
                previous[layer] = current

    def features(self, token, layer, experts, home=2):
        experts = np.asarray(experts, dtype=np.int64)
        count = len(experts)
        x = np.zeros((count, FEATURES), dtype=np.float32)
        if not count:
            return x
        x[:, 0] = np.log1p(self.age[token, layer, experts])
        x[:, 1] = self.count[token, layer, experts] == 0
        x[:, 2] = np.log1p(self.gap[token, layer, experts])
        x[:, 3] = np.log1p(self.heat32[token, layer, experts])
        x[:, 4] = np.log1p(self.heat256[token, layer, experts])
        x[:, 5] = np.log1p(self.count[token, layer, experts])
        x[:, 6] = self.profile_rank[layer, experts]
        x[:, 7] = np.log1p(token)
        x[:, 8] = self.jaccard[token, layer]
        x[:, 9] = self.current_size[token, layer] / 6
        x[:, 10] = self.shared[layer, experts]
        homes = np.broadcast_to(np.asarray(home, dtype=np.int64), (count,))
        x[:, 11] = homes == 3
        x[:, 12] = homes == 2
        x[:, 13] = homes == 0
        x[:, 14] = homes == 1
        x[:, 15 + layer] = 1
        x[:, 55] = 1
        x[:, 56:72] = self.projection[token, layer]
        x[:, 72:128] = self.prompt[token]
        return x

    def initial_ram(self, layer):
        return set(self.rank[layer][self.main:self.main + self.capacity])

    def finish_layer(self, layer, token):
        for slot, expert in enumerate(self.ids[token, layer]):
            if expert < 0:
                continue
            victim = int(self.victim[token, layer, slot])
            if victim >= 0:
                self.ram[layer].discard(victim)
            if self.before[token, layer, slot] == 3 and self.after[token, layer, slot] == 2:
                self.ram[layer].add(int(expert))

    def sample_ids(self, token, layer, stride):
        requested = [int(expert) for expert in self.ids[token, layer] if expert >= 0]
        selected = [expert for expert in requested if (token + layer + expert) % stride == 0]
        current = set(requested)
        residents = sorted(self.ram[layer] - current)
        selected.extend(expert for expert in residents if (token + layer + expert) % stride == 0)
        return selected, set(requested)

    def observation(self, token, layer, expert, home, horizon_index):
        distance = int(self.distances[token, layer, expert])
        horizon = self.horizons[horizon_index]
        end = int(self.request_end[token])
        if distance <= horizon and token + distance < end:
            return 1, token + distance
        if token + horizon < end:
            return 0, token + horizon
        return None

    def delayed_updates(self, stride=4, max_pending=PENDING_LABEL_CAP):
        if stride < 1 or max_pending < 1:
            raise ValueError('delayed-label stride and pending bound must be positive')
        pending = {}
        times = []
        count = 0
        serial = 0
        dropped = 0
        unresolved = 0
        peak = 0
        outputs = len(self.horizons)
        resolved_by_horizon = [0] * outputs
        dropped_by_horizon = [0] * outputs
        unresolved_by_horizon = [0] * outputs
        self.ram = [self.initial_ram(layer) for layer in range(self.layers)]
        for token in range(self.tokens):
            while times and times[0] <= token:
                available = heapq.heappop(times)
                for _, x, horizon, target in pending.pop(available, []):
                    yield x, horizon, target
                    count -= 1
            for layer in range(self.layers):
                experts, current = self.sample_ids(token, layer, stride)
                for expert in experts:
                    home = int(self.before[token, layer, list(self.ids[token, layer]).index(expert)]) \
                        if expert in current else 2
                    x = self.features(token, layer, [expert], home)[0]
                    for horizon in range(len(self.horizons)):
                        observation = self.observation(token, layer, expert, home, horizon)
                        if observation is None:
                            unresolved += 1
                            unresolved_by_horizon[horizon] += 1
                            continue
                        target, available = observation
                        item = (serial, x, horizon, target)
                        serial += 1
                        if count >= max_pending:
                            farthest = max(pending)
                            if farthest <= available:
                                dropped += 1
                                dropped_by_horizon[horizon] += 1
                                continue
                            dropped_item = pending[farthest].pop()
                            dropped += 1
                            dropped_by_horizon[dropped_item[2]] += 1
                            count -= 1
                            if not pending[farthest]:
                                del pending[farthest]
                        if available not in pending:
                            pending[available] = []
                            heapq.heappush(times, available)
                        pending[available].append(item)
                        count += 1
                        resolved_by_horizon[horizon] += 1
                        peak = max(peak, count)
                self.finish_layer(layer, token)
        for available in sorted(pending):
            for _, x, horizon, target in pending[available]:
                yield x, horizon, target
        self.delayed_stats = {'dropped_labels': dropped, 'max_pending': max_pending,
                              'peak_pending': peak, 'candidate_labels': serial,
                              'unresolved_labels': unresolved, 'resolved_labels': serial - dropped,
                              'resolved_by_horizon': resolved_by_horizon,
                              'dropped_by_horizon': dropped_by_horizon,
                              'unresolved_by_horizon': unresolved_by_horizon}

    def candidate_provider(self, model, base_reuse=None):
        def provide(token, layer, candidates):
            x = self.features(token, layer, candidates, home=2)
            return model.predict(x, base_reuse[token, layer][:, candidates] if base_reuse is not None else None)
        return provide


def fit_thresholds(views, stride=16, thresholds=4):
    samples = []
    for view in views:
        view.ram = [view.initial_ram(layer) for layer in range(view.layers)]
        for token in range(0, view.tokens, stride):
            for layer in range(view.layers):
                experts, current = view.sample_ids(token, layer, 1)
                if experts:
                    samples.append(view.features(token, layer, experts, 2))
                view.finish_layer(layer, token)
    if not samples:
        raise ValueError('threshold fitting needs training observations')
    x = np.concatenate(samples)
    quantiles = np.linspace(.2, .8, thresholds)
    return np.quantile(x, quantiles, axis=0).T.astype(np.float32)


def fit_prior(views, stride=16, return_support=False):
    outputs = len(views[0].horizons)
    if any(len(view.horizons) != outputs for view in views):
        raise ValueError('prior fitting needs a consistent horizon set')
    count = np.zeros(outputs, dtype=np.int64)
    positive = np.zeros(outputs, dtype=np.int64)
    for view in views:
        view.ram = [view.initial_ram(layer) for layer in range(view.layers)]
        for token in range(0, view.tokens, stride):
            for layer in range(view.layers):
                experts, current = view.sample_ids(token, layer, 1)
                for expert in experts:
                    home = 2
                    for horizon in range(outputs):
                        observation = view.observation(token, layer, expert, home, horizon)
                        if observation is not None:
                            target, _ = observation
                            count[horizon] += 1
                            positive[horizon] += target
                view.finish_layer(layer, token)
    prior = np.clip((positive + .5) / (count + 1), .001, .95)
    support = {'horizons': list(views[0].horizons), 'count': count.tolist(),
               'positive': positive.tolist(), 'views': len(views)}
    return (prior, support) if return_support else prior


def residual_observations(view, base_reuse, stride=4, max_samples=RESIDUAL_SAMPLE_CAP, seed=0):
    if stride < 1 or max_samples < 1:
        raise ValueError('residual stride and sample bound must be positive')
    xs, residuals, valid = [], [], []
    outputs = len(view.horizons)
    if base_reuse.shape[-2] != outputs:
        raise ValueError('residual baseline and horizon geometry differ')
    rng = np.random.default_rng(seed)
    seen = 0
    view.ram = [view.initial_ram(layer) for layer in range(view.layers)]
    for token in range(view.tokens):
        for layer in range(view.layers):
            experts, current = view.sample_ids(token, layer, stride)
            for expert in experts:
                seen += 1
                if len(xs) < max_samples:
                    slot = len(xs)
                else:
                    slot = int(rng.integers(seen))
                    if slot >= max_samples:
                        continue
                home = int(view.before[token, layer, list(view.ids[token, layer]).index(expert)]) \
                    if expert in current else 2
                x = view.features(token, layer, [expert], home)[0]
                target = np.zeros(outputs, dtype=np.float64)
                usable = np.zeros(outputs, dtype=bool)
                for horizon in range(outputs):
                    observation = view.observation(token, layer, expert, home, horizon)
                    if observation is not None:
                        target[horizon], _ = observation
                        usable[horizon] = True
                residual = target - base_reuse[token, layer, :, expert]
                if slot == len(xs):
                    xs.append(x)
                    residuals.append(residual)
                    valid.append(usable)
                else:
                    xs[slot] = x
                    residuals[slot] = residual
                    valid[slot] = usable
            view.finish_layer(layer, token)
    if not xs:
        raise ValueError('residual training needs observations')
    view.residual_stats = {'observed_candidates': seen, 'reservoir_samples': len(xs),
                           'max_samples': max_samples, 'seed': seed}
    return np.asarray(xs, dtype=np.float32), np.asarray(residuals), np.asarray(valid, dtype=bool)
